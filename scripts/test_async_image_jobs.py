"""Run real-model HTTP checks against vLLM-Omni's async image API.

Dependencies: httpx and Pillow. Start Omni separately before running this client.
The script sends HTTP requests to --base-url and saves the test results.
"""

import argparse
import base64
import hashlib
import io
import json
import logging
import sys
import time
import zipfile
from pathlib import Path

import httpx
from PIL import Image, ImageStat


def check(condition, message):
    if not condition:
        raise AssertionError(message)


class ImageJobTest:
    def __init__(self, args, *, base="/v1/images/jobs", logger_name="async_image_jobs"):
        self.args = args
        self.output = args.output_dir.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.logger = logging.Logger(logger_name, level=logging.INFO)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
        for handler in (
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(self.output / "client.log", mode="w", encoding="utf-8"),
        ):
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30, trust_env=False)
        self.base = base
        self.job_ids = []
        self.report = {
            "base_url": args.base_url,
            "cases": [],
            "jobs": [],
            "passed": False,
        }

    def record(self, name, **details):
        item = {"case": name, **details}
        self.report["cases"].append(item)
        self.logger.info("[Passed] %s", json.dumps(item, ensure_ascii=False))

    def ready(self):
        self.logger.info("[Health check] GET %s/health", self.args.base_url.rstrip("/"))
        deadline = time.monotonic() + self.args.ready_timeout
        while time.monotonic() < deadline:
            try:
                response = self.client.get("/health", timeout=2)
                if response.status_code == 200:
                    models = self.client.get("/v1/models").raise_for_status().json()["data"]
                    self.model = models[0]["id"]
                    self.report["model"] = self.model
                    self.record("server_ready", model=self.model)
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.5)
        raise TimeoutError(
            f"Omni at {self.args.base_url} did not become ready within "
            f"{self.args.ready_timeout} seconds. Start the service separately."
        )

    def submit(self, **changes):
        payload = {
            "model": self.model,
            "prompt": "A small red cabin beside a blue lake, green pine trees, sunny day, watercolor painting",
            "size": self.args.size,
            "n": 1,
            "num_inference_steps": self.args.steps,
            "guidance_scale": 7.5,
            "generator_device": "cpu",
            "seed": 42,
            **changes,
        }
        self.logger.info(
            "[Submit] POST %s | size=%s n=%s steps=%s response_format=%s",
            self.base,
            payload["size"],
            payload["n"],
            payload["num_inference_steps"],
            payload.get("response_format", "omitted"),
        )
        return self.submit_payload(payload)

    def submit_payload(self, payload, *, form=False):
        started = time.monotonic()
        # Closing this connection after acceptance checks that generation can
        # continue independently of the original client's TCP connection.
        with httpx.Client(base_url=self.args.base_url, timeout=30, trust_env=False) as submitter:
            response = submitter.post(self.base, **({"data": payload} if form else {"json": payload}))
        elapsed = time.monotonic() - started
        self.logger.info("[Submit response] HTTP %s | elapsed=%.3f s", response.status_code, elapsed)
        check(
            response.status_code == 200,
            f"Submit failed: {response.status_code} {response.text}",
        )
        job = response.json()
        check(
            job["status"] == "queued" and job.get("id"),
            f"Unexpected acceptance record: {job}",
        )
        self.job_ids.append(job["id"])
        self.report["jobs"].append(
            {
                "id": job["id"],
                "payload": payload,
                "submit_seconds": elapsed,
            }
        )
        self.logger.info(
            "[Job created] job_id=%s | status=%s | Submission connection closed",
            job["id"],
            job["status"],
        )
        return job["id"]

    def wait(self, job_id):
        path = f"{self.base}/{job_id}"
        self.logger.info("[Poll] GET %s | job_id=%s", path, job_id)
        started = time.monotonic()
        deadline = time.monotonic() + self.args.timeout
        observed = []
        last_logged_at = 0
        polls = 0
        while time.monotonic() < deadline:
            response = self.client.get(path)
            polls += 1
            job = response.json()
            check(
                "status" in job,
                f"Missing job record: {response.status_code} {response.text}",
            )
            changed = not observed or observed[-1] != job["status"]
            now = time.monotonic()
            if changed or now - last_logged_at >= 1:
                self.logger.info(
                    "[Job status] job_id=%s | HTTP %s | status=%s progress=%s | poll=%s elapsed=%.2f s",
                    job_id,
                    response.status_code,
                    job["status"],
                    job.get("progress"),
                    polls,
                    now - started,
                )
                last_logged_at = now
            if changed:
                observed.append(job["status"])
            if job["status"] in {"completed", "failed"}:
                self.report["jobs"][-1].update(result=job, observed_states=observed)
                if job["status"] == "failed":
                    self.logger.error(
                        "[Generation failed] job_id=%s | error=%s",
                        job_id,
                        json.dumps(job.get("error"), ensure_ascii=False),
                    )
                check(job["status"] == "completed", f"Unexpected job result: {job}")
                self.logger.info("[Generation complete] job_id=%s | Ready to download", job_id)
                return job
            time.sleep(0.1)
        raise TimeoutError(f"Job {job_id} did not finish in {self.args.timeout} seconds")

    def download(self, job_id):
        path = f"{self.base}/{job_id}/content"
        self.logger.info("[Download] GET %s | job_id=%s", path, job_id)
        started = time.monotonic()
        response = self.client.get(path)
        self.logger.info(
            "[Download response] job_id=%s | HTTP %s | type=%s bytes=%s | elapsed=%.3f s",
            job_id,
            response.status_code,
            response.headers.get("content-type"),
            len(response.content),
            time.monotonic() - started,
        )
        return response.raise_for_status()

    def image(self, data):
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            expected = tuple(map(int, self.args.size.split("x")))
            check(image.size == expected, f"Unexpected image size {image.size}")
            check(
                max(ImageStat.Stat(image.convert("RGB")).stddev) > 0.1,
                "Generated image is constant",
            )
            return {
                "size": image.size,
                "format": image.format,
                "sha256": hashlib.sha256(data).hexdigest(),
            }

    def delete(self, job_id):
        self.logger.info("[Delete] DELETE %s/%s | job_id=%s", self.base, job_id, job_id)
        deadline = time.monotonic() + 15
        while True:
            response = self.client.delete(f"{self.base}/{job_id}")
            self.logger.info("[Delete response] job_id=%s | HTTP %s", job_id, response.status_code)
            if response.status_code != 409 or time.monotonic() >= deadline:
                break
            time.sleep(0.2)
        check(response.status_code in {200, 404}, f"Delete failed: {response.text}")
        check(
            self.client.get(f"{self.base}/{job_id}").status_code == 404,
            "Deleted metadata still available",
        )
        check(
            self.client.get(f"{self.base}/{job_id}/content").status_code == 404,
            "Deleted content still available",
        )

    def check_json_images(self, count, explicit):
        options = {"response_format": "b64_json"} if explicit else {}
        case = f"b64_json_{'explicit' if explicit else 'default'}_n{count}"
        job_id = self.submit(n=count, **options)
        job = self.wait(job_id)
        check(job["media_type"] == "application/json", "Unexpected result media type")
        check(job["file_name"].endswith(".json"), "Expected a JSON filename")
        listing = self.client.get(self.base).raise_for_status().json()["data"]
        entry = next(item for item in listing if item["id"] == job_id)
        for metadata in (job, entry):
            check("data" not in metadata and "b64_json" not in metadata, "Unexpected image data in metadata")
        response = self.download(job_id)
        check(response.headers["content-type"].split(";")[0] == "application/json", "Expected JSON")
        items = response.json()["data"]
        check(len(items) == count, "Unexpected image count")
        images = []
        for index, item in enumerate(items):
            data = base64.b64decode(item["b64_json"], validate=True)
            details = self.image(data)
            check(details["format"] == "PNG", "Expected PNG")
            images.append(details)
            (self.output / f"{case}_{index}.png").write_bytes(data)
        (self.output / f"{case}.json").write_bytes(response.content)
        self.logger.info("[Decoded] job_id=%s | %s PNG image(s) from data[].b64_json", job_id, count)
        self.delete(job_id)
        self.record(case, images=images)

    def run(self):
        job_id = self.submit(response_format="file")
        result = self.wait(job_id)
        check(result["progress"] == 100, "Completed progress must equal 100")
        response = self.download(job_id)
        details = self.image(response.content)
        (self.output / "single.png").write_bytes(response.content)
        self.logger.info("[Saved] job_id=%s | %s", job_id, self.output / "single.png")
        check(
            self.download(job_id).content == response.content,
            "Repeated download changed bytes",
        )
        listing = self.client.get(self.base).raise_for_status().json()
        check(
            job_id in {job["id"] for job in listing["data"]},
            "Completed job missing from list",
        )
        page = self.client.get(self.base, params={"limit": 0}).raise_for_status().json()
        check(page["data"] == [] and page["has_more"], "List pagination mismatch")
        check(
            self.client.get(f"/v1/audio/speech/jobs/{job_id}").status_code == 404,
            "Cross-modality lookup succeeded",
        )
        self.record("single_image_and_closed_submit_connection", **details)
        self.delete(job_id)
        self.record("completed_job_deletion")

        job_id = self.submit(response_format="file", n=2, num_inference_steps=max(1, self.args.steps // 2))
        self.wait(job_id)
        response = self.download(job_id)
        check(
            response.headers["content-type"].startswith("application/zip"),
            "Multiple outputs must be a ZIP",
        )
        (self.output / "multiple.zip").write_bytes(response.content)
        self.logger.info("[Saved] job_id=%s | %s", job_id, self.output / "multiple.zip")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = archive.namelist()
            check(len(names) == 2, f"Expected two images, got {names}")
            images = [self.image(archive.read(name)) for name in names]
        self.record("multiple_image_zip", images=images)
        self.delete(job_id)

        for count in (1, 2):
            for explicit in (False, True):
                self.check_json_images(count, explicit)

        for invalid in [
            {"n": 0},
            {"model": "missing-model"},
            {"size": "0x1"},
            {"response_format": "url"},
        ]:
            response = self.client.post(self.base, json={"prompt": "test", **invalid})
            check(
                response.status_code in {400, 404, 422},
                f"Invalid input was accepted: {response.text}",
            )
            check("id" not in response.json(), "Rejected submission returned a job ID")
        check(
            self.client.get(f"{self.base}/missing-id").status_code == 404,
            "Unknown ID lookup must return 404",
        )
        self.record("invalid_submissions_and_unknown_id")

        job_id = self.submit(num_inference_steps=max(8, self.args.steps * 2))
        self.logger.info("[Cancellation] Waiting for job_id=%s to start", job_id)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = self.client.get(f"{self.base}/{job_id}").json()["status"]
            if status != "queued":
                break
            time.sleep(0.05)
        check(status == "in_progress", f"Cancellation job must be active, got {status}")
        self.logger.info("[Cancellation] job_id=%s | status=%s, sending DELETE", job_id, status)
        self.delete(job_id)
        self.record("active_job_cancellation")

        self.logger.info("[Synchronous generation] POST /v1/images/generations")
        response = self.client.post(
            "/v1/images/generations",
            json={
                "prompt": "A red cabin beside a lake",
                "size": self.args.size,
                "num_inference_steps": 1,
                "guidance_scale": 7.5,
                "seed": 43,
                "generator_device": "cpu",
                "response_format": "file",
            },
        ).raise_for_status()
        details = self.image(response.content)
        (self.output / "synchronous.png").write_bytes(response.content)
        self.logger.info("[Saved] %s", self.output / "synchronous.png")
        self.record("synchronous_image_regression", **details)

        if self.args.ttl_seconds > 0:
            job_id = self.submit(num_inference_steps=1)
            self.wait(job_id)
            self.logger.info("[Expiration] job_id=%s | Waiting for TTL cleanup", job_id)
            deadline = time.monotonic() + self.args.ttl_seconds + 10
            while time.monotonic() < deadline:
                if self.client.get(f"{self.base}/{job_id}").status_code == 404:
                    break
                time.sleep(0.2)
            check(
                self.client.get(f"{self.base}/{job_id}").status_code == 404,
                "TTL did not remove metadata",
            )
            check(
                self.client.get(f"{self.base}/{job_id}/content").status_code == 404,
                "TTL did not remove content",
            )
            self.record("ttl_expiration")
        self.report["passed"] = True

    def close(self):
        self.logger.info("[Cleanup] Cleaning up %s jobs from this run", len(self.job_ids))
        for job_id in self.job_ids:
            try:
                self.client.delete(f"{self.base}/{job_id}")
            except httpx.TransportError as exc:
                self.logger.warning("[Cleanup warning] job_id=%s | %s", job_id, exc)
        self.client.close()
        (self.output / "report.json").write_text(json.dumps(self.report, ensure_ascii=False, indent=2))
        self.logger.info("[Report saved] %s", self.output / "report.json")
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18096")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "real-image-test",
    )
    parser.add_argument("--size", default="256x256")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--ready-timeout", type=float, default=30)
    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=0,
        help="Must match the server's configured file TTL",
    )
    args = parser.parse_args()
    runner = ImageJobTest(args)
    try:
        runner.ready()
        runner.run()
        print("ALL_REAL_IMAGE_CHECKS_PASSED", flush=True)
    except Exception as exc:
        runner.report["error"] = str(exc)
        runner.logger.error("[Test failed] %s", exc)
        raise
    finally:
        runner.close()


if __name__ == "__main__":
    main()
