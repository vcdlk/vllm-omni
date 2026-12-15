"""Test an already-running Omni general-audio or video service.

The client submits a job, polls its ID, downloads the result and deletes it.
It never starts or stops Omni. Dependencies match test_async_image_jobs.py.
"""

import argparse
import hashlib
import io
import json
import time
import wave
from pathlib import Path

from test_async_image_jobs import ImageJobTest, check


class MediaJobTest(ImageJobTest):
    def __init__(self, args):
        base = "/v1/videos/jobs" if args.kind == "video" else "/v1/audio/generate/jobs"
        super().__init__(args, base=base, logger_name=f"async_{args.kind}_jobs")

    def run(self):
        if self.args.kind == "video":
            payload = {
                "model": self.model,
                "prompt": self.args.prompt,
                "seconds": str(self.args.seconds),
                "size": self.args.size,
                "num_inference_steps": self.args.steps,
            }
        else:
            payload = {
                "model": self.model,
                "input": self.args.prompt,
                "audio_length": self.args.seconds,
                "response_format": "wav",
                "num_inference_steps": self.args.steps,
            }
        payload.update(self.args.extra_json)
        self.logger.info("[Submit] POST %s | %s", self.base, json.dumps(payload, ensure_ascii=False))
        job_id = self.submit_payload(payload, form=self.args.kind == "video")
        result = self.wait(job_id)
        check(result["progress"] == 100, "Completed progress must equal 100")
        response = self.download(job_id)
        check(bool(response.content), "Empty generation output")
        if self.args.kind == "video":
            check(response.headers["content-type"].startswith("video/mp4"), "Expected MP4")
            check(response.content[4:8] == b"ftyp", "Missing MP4 file header")
            extension = "mp4"
            legacy = f"/v1/videos/{job_id}"
            self.logger.info("[Legacy API] GET %s", legacy)
            check(self.client.get(legacy).raise_for_status().json()["id"] == job_id, "Legacy lookup mismatch")
            check(
                self.client.get(f"{legacy}/content").raise_for_status().content == response.content,
                "Legacy download mismatch",
            )
        else:
            extension = "wav"
            with wave.open(io.BytesIO(response.content)) as audio:
                check(audio.getnframes() > 0, "Empty WAV audio")
                self.logger.info(
                    "[Audio] %s Hz | channels=%s | duration=%.3f s",
                    audio.getframerate(),
                    audio.getnchannels(),
                    audio.getnframes() / audio.getframerate(),
                )
        for name, value in result.get("output_headers", {}).items():
            check(response.headers.get(name) == value, f"Download lost header {name}")
        target = self.output / f"result.{extension}"
        target.write_bytes(response.content)
        self.logger.info("[Saved] %s | bytes=%s", target, len(response.content))
        check(self.download(job_id).content == response.content, "Repeated download changed bytes")
        listing = self.client.get(self.base).raise_for_status().json()
        check(job_id in {item["id"] for item in listing["data"]}, "Job missing from list")
        if self.args.kind == "audio":
            page = self.client.get(self.base, params={"limit": 0}).raise_for_status().json()
            check(page["data"] == [] and page["has_more"], "Pagination mismatch")
            check(self.client.get(f"/v1/audio/speech/jobs/{job_id}").status_code == 404, "Cross-type lookup")
            check(response.headers["content-type"].startswith("audio/"), "Expected audio")
        self.record(
            "submit_poll_download",
            file=str(target),
            bytes=len(response.content),
            sha256=hashlib.sha256(response.content).hexdigest(),
        )
        self.delete(job_id)
        check(
            self.client.get(f"{self.base}/{job_id}/content").status_code == 404, "Deleted content is still accessible"
        )
        if self.args.kind == "video":
            check(self.client.get(legacy).status_code == 404, "Legacy metadata survived deletion")
        self.record("job_deletion")
        if self.args.kind == "audio" and self.args.check_lifecycle:
            candidate = self.submit_payload({**payload, "num_inference_steps": 16})
            status = self.client.get(f"{self.base}/{candidate}").raise_for_status().json()["status"]
            check(status in ("queued", "in_progress"), f"Expected active job, got {status}")
            self.delete(candidate)
            self.record("job_cancellation", status_before_delete=status)
            self.logger.info("[Synchronous generation] POST /v1/audio/generate")
            sync = self.client.post("/v1/audio/generate", json=payload, timeout=self.args.timeout).raise_for_status()
            with wave.open(io.BytesIO(sync.content)) as wav:
                check(wav.getnframes() > 0, "Empty synchronous WAV")
                self.record("synchronous_audio", sample_rate=wav.getframerate(), channels=wav.getnchannels())
        if self.args.kind == "audio" and self.args.ttl_seconds > 0:
            candidate = self.submit_payload(payload)
            self.wait(candidate)
            self.logger.info("[Expiration] job_id=%s | Waiting for TTL cleanup", candidate)
            deadline = time.monotonic() + self.args.ttl_seconds + 10
            while self.client.get(f"{self.base}/{candidate}").status_code != 404:
                check(time.monotonic() < deadline, "Metadata did not expire")
                time.sleep(0.2)
            check(self.client.get(f"{self.base}/{candidate}/content").status_code == 404, "Output did not expire")
            self.record("ttl_expiration")
        self.report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("audio", "video"), required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--prompt", default="Gentle rain in a quiet forest")
    parser.add_argument("--seconds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--size", default="256x256")
    parser.add_argument(
        "--extra-json", type=json.loads, default={}, help="Additional request parameters as a JSON object"
    )
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--ready-timeout", type=float, default=30)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-lifecycle", action="store_true", help="Check audio cancellation and sync generation")
    parser.add_argument("--ttl-seconds", type=int, default=0)
    args = parser.parse_args()
    check(isinstance(args.extra_json, dict), "--extra-json must be a JSON object")
    args.output_dir = args.output_dir or Path(__file__).resolve().parent / f"{args.kind}-test"
    runner = MediaJobTest(args)
    try:
        runner.ready()
        runner.run()
        print("ALL_MEDIA_CHECKS_PASSED", flush=True)
    except Exception as exc:
        runner.report["error"] = str(exc)
        runner.logger.error("[Test failed] %s", exc)
        raise
    finally:
        runner.close()


if __name__ == "__main__":
    main()
