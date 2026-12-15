"""Test an already-running Omni speech service through its HTTP APIs.

Dependencies: httpx and Pillow, shared with test_async_image_jobs.py beside
this script. Speech files are checked with Python's standard wave module.
"""

import argparse
import hashlib
import io
import json
import time
import wave
from pathlib import Path

from test_async_image_jobs import ImageJobTest, check


class SpeechJobTest(ImageJobTest):
    def __init__(self, args):
        super().__init__(
            args, base="/v1/audio/speech/jobs", logger_name="async_speech_jobs"
        )

    def payload(self):
        payload = {
            "model": self.model,
            "input": self.args.text,
            "response_format": "wav",
            "stream": False,
        }
        for name in ("voice", "language", "ref_audio", "ref_text"):
            value = getattr(self.args, name)
            if value is not None:
                if name == "ref_audio" and not value.startswith(
                    ("http://", "https://", "data:", "file://")
                ):
                    value = Path(value).expanduser().resolve(strict=True).as_uri()
                payload[name] = value
        return payload

    def submit(self):
        payload = self.payload()
        self.logger.info(
            "[Submit] POST %s | text=%s | voice=%s format=wav",
            self.base,
            self.args.text,
            self.args.voice,
        )
        return self.submit_payload(payload)

    def save_audio(self, response, filename):
        check(
            len(response.content) >= 44,
            "WAV response is missing its header or is truncated",
        )
        check(
            response.headers.get("content-type", "").split(";", 1)[0]
            in {"audio/wav", "audio/x-wav", "audio/wave"},
            f"Expected WAV audio, got {response.headers.get('content-type')}",
        )
        with wave.open(io.BytesIO(response.content), "rb") as audio:
            rate = audio.getframerate()
            channels = audio.getnchannels()
            frames = audio.getnframes()
            check(rate > 0 and channels > 0 and frames > 0, "Empty WAV audio")
            samples = audio.readframes(frames)
            check(
                len(samples) == frames * channels * audio.getsampwidth(),
                "WAV sample data is incomplete",
            )
            if "x-audio-sample-rate" in response.headers:
                check(
                    int(response.headers["x-audio-sample-rate"]) == rate,
                    "Sample rate header differs from WAV metadata",
                )
            if "x-audio-channels" in response.headers:
                check(
                    int(response.headers["x-audio-channels"]) == channels,
                    "Channel header differs from WAV metadata",
                )
        target = self.output / filename
        target.write_bytes(response.content)
        self.logger.info("[Saved] %s", target)
        return {
            "file": str(target),
            "format": "WAV",
            "sample_rate": rate,
            "channels": channels,
            "frames": frames,
            "duration_seconds": frames / rate,
            "bytes": len(response.content),
            "sha256": hashlib.sha256(response.content).hexdigest(),
        }

    def run(self):
        job_id = self.submit()
        result = self.wait(job_id)
        check(result["progress"] == 100, "Completed progress must equal 100")
        response = self.download(job_id)
        details = self.save_audio(response, "speech.wav")
        for name, value in result.get("output_headers", {}).items():
            check(
                response.headers.get(name) == value,
                f"Download lost the saved speech header {name}",
            )
        self.logger.info(
            "[Audio] job_id=%s | rate=%s Hz channels=%s duration=%.3f s | headers=%s",
            job_id,
            details["sample_rate"],
            details["channels"],
            details["duration_seconds"],
            json.dumps(result.get("output_headers", {}), ensure_ascii=False),
        )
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
            self.client.get(f"/v1/images/jobs/{job_id}").status_code == 404,
            "Cross-modality lookup succeeded",
        )
        self.record("speech_and_closed_submit_connection", **details)
        self.delete(job_id)
        self.record("completed_job_deletion")

        job_id = self.submit()
        self.logger.info("[Cancellation] Checking status for job_id=%s", job_id)
        status = self.client.get(f"{self.base}/{job_id}").json()["status"]
        if status in {"queued", "in_progress"}:
            self.logger.info(
                "[Cancellation] job_id=%s | status=%s, sending DELETE", job_id, status
            )
            self.delete(job_id)
            self.record("job_cancellation", status_before_delete=status)
        else:
            check(status == "completed", f"Unexpected cancellation job state: {status}")
            self.delete(job_id)
            self.logger.info("[Cancellation] Job already completed. Checking deletion only.")
            self.record("job_cancellation", skipped=True, reason="Already completed")

        self.logger.info("[Synchronous generation] POST /v1/audio/speech")
        response = self.client.post(
            "/v1/audio/speech", json=self.payload(), timeout=self.args.timeout
        ).raise_for_status()
        details = self.save_audio(response, "synchronous.wav")
        self.record("synchronous_speech_regression", **details)

        if self.args.ttl_seconds > 0:
            job_id = self.submit()
            self.wait(job_id)
            self.logger.info("[Expiration] job_id=%s | Waiting for TTL cleanup", job_id)
            self.wait_for_expiration(job_id)
            self.record("ttl_expiration")
        self.report["passed"] = True

    def wait_for_expiration(self, job_id):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18097")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "speech-test",
    )
    parser.add_argument(
        "--text", default="Hello, this is an asynchronous speech generation test."
    )
    parser.add_argument("--voice", help="A built-in voice or an uploaded voice ID")
    parser.add_argument("--language")
    parser.add_argument(
        "--ref-audio", help="Reference audio URI for models that require voice cloning"
    )
    parser.add_argument("--ref-text", help="Transcript of the reference audio")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--ready-timeout", type=float, default=30)
    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=0,
        help="Must match the server's configured file TTL; 0 skips expiration checks",
    )
    args = parser.parse_args()
    runner = SpeechJobTest(args)
    try:
        runner.ready()
        runner.run()
        print("ALL_SPEECH_CHECKS_PASSED", flush=True)
    except Exception as exc:
        runner.report["error"] = str(exc)
        runner.logger.error("[Test failed] %s", exc)
        raise
    finally:
        runner.close()


if __name__ == "__main__":
    main()
