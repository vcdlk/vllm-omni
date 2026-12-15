"""Exercise video jobs on an already-running Omni server; never launch a server.

Defaults target Erland/tiny-wan2.2-t2v-a14b-debug: 64x64, 5 frames, 1 step.
Dependencies: httpx, Pillow (shared HTTP client helpers) and av (MP4 decode).
"""

import argparse
import hashlib
import io
import time
from pathlib import Path

import av

from test_async_image_jobs import ImageJobTest, check


class VideoJobTest(ImageJobTest):
    def __init__(self, args):
        super().__init__(args, base="/v1/videos/jobs", logger_name="async_video_jobs")

    def payload(self):
        return {
            "model": self.model,
            "prompt": self.args.prompt,
            "size": self.args.size,
            "num_frames": self.args.num_frames,
            "fps": self.args.fps,
            "num_inference_steps": self.args.steps,
            "guidance_scale": self.args.guidance_scale,
            "seed": self.args.seed,
        }

    def submit(self):
        self.logger.info(
            "[Submit] POST %s | size=%s frames=%s fps=%s steps=%s",
            self.base,
            self.args.size,
            self.args.num_frames,
            self.args.fps,
            self.args.steps,
        )
        return self.submit_payload(self.payload(), form=True)

    def save_video(self, response, filename):
        check(
            response.headers.get("content-type", "").split(";", 1)[0] == "video/mp4",
            "Expected MP4 response",
        )
        check(bool(response.content), "Empty video output")
        expected_size = tuple(map(int, self.args.size.lower().split("x")))
        with av.open(io.BytesIO(response.content)) as container:
            check(bool(container.streams.video), "MP4 contains no video stream")
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else None
            frames = list(container.decode(stream))
            check(
                len(frames) == self.args.num_frames,
                f"Expected {self.args.num_frames} frames, got {len(frames)}",
            )
            check(
                all((frame.width, frame.height) == expected_size for frame in frames),
                "Decoded video size mismatch",
            )
            check(
                fps is not None and abs(fps - self.args.fps) < 0.01,
                f"Unexpected output FPS: {fps}",
            )
            preview = self.output / f"{Path(filename).stem}-first-frame.png"
            frames[0].to_image().save(preview)
        target = self.output / filename
        target.write_bytes(response.content)
        details = {
            "file": str(target),
            "preview": str(preview),
            "size": list(expected_size),
            "frames": len(frames),
            "fps": fps,
            "duration_seconds": len(frames) / fps,
            "bytes": len(response.content),
            "sha256": hashlib.sha256(response.content).hexdigest(),
        }
        self.logger.info(
            "[Video decoded] size=%s frames=%s fps=%s duration=%.3f s",
            details["size"],
            details["frames"],
            fps,
            details["duration_seconds"],
        )
        self.logger.info("[Saved] %s | First frame: %s", target, preview)
        return details

    def check_legacy_routes(self, job_id, content):
        legacy = f"/v1/videos/{job_id}"
        self.logger.info("[Legacy API] GET %s and download via legacy route", legacy)
        status = self.client.get(legacy).raise_for_status().json()
        check(
            status["id"] == job_id and status["status"] == "completed",
            "Legacy status lookup mismatch",
        )
        check(
            self.client.get(f"{legacy}/content").raise_for_status().content == content,
            "Legacy download mismatch",
        )
        listing = self.client.get("/v1/videos").raise_for_status().json()
        check(
            job_id in {job["id"] for job in listing["data"]},
            "Job missing from legacy list",
        )

    def run(self):
        job_id = self.submit()
        result = self.wait(job_id)
        check(result["progress"] == 100, "Completed progress must equal 100")
        response = self.download(job_id)
        details = self.save_video(response, "video.mp4")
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
            "Cross-type lookup succeeded",
        )
        self.check_legacy_routes(job_id, response.content)
        self.record("video_and_closed_submit_connection", **details)
        self.delete(job_id)
        check(
            self.client.get(f"/v1/videos/{job_id}").status_code == 404,
            "Legacy record survived deletion",
        )
        self.record("completed_job_deletion")

        job_id = self.submit()
        status = (
            self.client.get(f"{self.base}/{job_id}").raise_for_status().json()["status"]
        )
        check(
            status in {"queued", "in_progress", "completed"},
            f"Unexpected cancellation candidate: {status}",
        )
        self.logger.info("[Cancellation] job_id=%s | status=%s", job_id, status)
        self.delete(job_id)
        self.record(
            "job_cancellation",
            status_before_delete=status,
            skipped=status == "completed",
        )

        if self.args.check_sync:
            self.logger.info("[Synchronous generation] POST /v1/videos/sync")
            response = self.client.post(
                "/v1/videos/sync",
                data=self.payload(),
                timeout=self.args.timeout,
            ).raise_for_status()
            self.record(
                "synchronous_video", **self.save_video(response, "synchronous.mp4")
            )

        if self.args.ttl_seconds > 0:
            job_id = self.submit()
            result = self.wait(job_id)
            check(
                result.get("expires_at") is not None, "Server did not enable file TTL"
            )
            self.logger.info(
                "[Expiration] job_id=%s | expires_at=%s", job_id, result["expires_at"]
            )
            deadline = (
                time.monotonic()
                + self.args.ttl_seconds
                + self.args.ttl_sweep_interval
                + 10
            )
            while time.monotonic() < deadline:
                if self.client.get(f"{self.base}/{job_id}").status_code == 404:
                    break
                time.sleep(0.5)
            for path in (
                f"{self.base}/{job_id}",
                f"{self.base}/{job_id}/content",
                f"/v1/videos/{job_id}",
            ):
                check(
                    self.client.get(path).status_code == 404,
                    f"TTL did not remove {path}",
                )
            self.record("ttl_expiration")
        self.report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18100")
    parser.add_argument("--prompt", default="A small boat on a calm lake")
    parser.add_argument("--size", default="64x64")
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--fps", type=float, default=8)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--ready-timeout", type=float, default=30)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "video-test",
    )
    parser.add_argument(
        "--check-sync",
        action="store_true",
        help="Also generate and decode through /v1/videos/sync",
    )
    parser.add_argument(
        "--ttl-seconds",
        type=int,
        default=0,
        help="Match server file TTL; 0 skips expiration checks",
    )
    parser.add_argument(
        "--ttl-sweep-interval",
        type=int,
        default=300,
        help="Match the server's TTL sweep interval",
    )
    args = parser.parse_args()
    check(
        args.num_frames > 0 and args.steps > 0 and args.fps > 0,
        "Frames, steps, and FPS must be positive",
    )
    runner = VideoJobTest(args)
    try:
        runner.ready()
        runner.run()
        print("ALL_VIDEO_CHECKS_PASSED", flush=True)
    except Exception as exc:
        runner.report["error"] = str(exc)
        runner.logger.error("[Test failed] %s", exc)
        raise
    finally:
        runner.close()


if __name__ == "__main__":
    main()
