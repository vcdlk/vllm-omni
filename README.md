# Asynchronous media job tests on Apple Silicon

All four clients passed on 2026-12-15 using [vLLM-Omni 87f9cabf](https://github.com/vcdlk/vllm-omni/commit/87f9cabfbed456f3783d6d31c172469f7914981f), vLLM 0.35.0 and MPS. The image, speech and video servers ran concurrently with separate storage directories. Clients ran sequentially. General audio ran separately on the same source revision.

[Download logs, reports, scripts and a two-image JSON response](./async-media-e2e-87f9cabf.zip)

| Model | Port | Output | Evidence |
| --- | --- | --- | --- |
| segmind/tiny-sd | 18196 | 256 × 256 PNG, ZIP and Base64 JSON | [Client](image/client.log) · [Server](image/server.log) · [Report](image/report.json) |
| OpenMOSS-Team/MOSS-TTS-Nano | 18198 | 48 kHz mono WAV | [Client](speech/client.log) · [Server](speech/server.log) · [Report](speech/report.json) |
| Erland/tiny-wan2.2-t2v-a14b-debug | 18200 | 64 × 64 MP4, 5 frames at 8 fps | [Client](video/client.log) · [Server](video/server.log) · [Report](video/report.json) |
| Tiny Stable Audio (random weights) | 18201 | 44.1 kHz stereo WAV, 4 s | [Client](audio/client.log) · [Server](audio/server.log) · [Report](audio/report.json) |

Each client submitted a job, closed the connection, polled by ID, downloaded and decoded the result, checked repeat downloads, pagination and cross-type isolation, then deleted the job. Separate jobs exercised cancellation and expiration. Synchronous requests were also checked. Search by job ID across logs. Local paths have been redacted.

Image tests covered default and explicit b64_json for one and two images, plus file output for both counts. Video tests also checked the legacy routes.

## General audio fixture

The single-head, randomly initialized Stable Audio pipeline exercises inference and WAV delivery through /v1/audio/generate/jobs. It does not measure prompt fidelity or validate a pretrained checkpoint. An earlier two-head fixture failed MPS warmup with a tensor stride error. The successful run used the supplied single-head builder without modifying Omni.

Run from the bundle root in an Omni environment on the tested revision with MPS enabled. The HTTP clients require httpx, Pillow and av. Use the same TTL settings for all servers.

```bash
python scripts/make_tiny_audio.py
export VLLM_OMNI_SERVER_STORAGE__FILE_TTL=10
export VLLM_OMNI_SERVER_STORAGE__TTL_SWEEP_INTERVAL=2
vllm serve "$PWD/scripts/tiny-stable-audio" --omni --host 127.0.0.1 --port 18201 --diffusion-attention-backend TORCH_SDPA --dtype float32
```

In a separate terminal, run the clients against their respective servers. Supply a server-accessible WAV file and its transcript for speech.

```bash
python scripts/test_async_image_jobs.py --base-url http://127.0.0.1:18196 --ttl-seconds 10
python scripts/test_async_speech_jobs.py --base-url http://127.0.0.1:18198 --ref-audio "$REF_AUDIO" --ref-text "$REF_TEXT" --ttl-seconds 10
python scripts/test_async_video_jobs.py --base-url http://127.0.0.1:18200 --check-sync --ttl-seconds 10 --ttl-sweep-interval 2
python scripts/test_async_media_jobs.py --kind audio --base-url http://127.0.0.1:18201 --seconds 4 --steps 4 --check-lifecycle --ttl-seconds 10
```
