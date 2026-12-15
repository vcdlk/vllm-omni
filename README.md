# Async media jobs on Apple Silicon

Tested vLLM-Omni commit 1ba954d694ff829b2551de223655eedb16999542 on 2026-12-15 using MPS. All three servers ran concurrently. The HTTP clients ran sequentially.

| Model | Port | Result |
| --- | --- | --- |
| segmind/tiny-sd (256x256, 4 steps, file and b64_json output) | 18196 | Passed |
| OpenMOSS-Team/MOSS-TTS-Nano (WAV) | 18198 | Passed |
| Erland/tiny-wan2.2-t2v-a14b-debug (64x64, 5 frames, 8 fps) | 18200 | Passed |

Start with run.log for timing. Each directory contains client.log, console.log, server.log and report.json. Search for a job ID across files to match requests. Local path prefixes were replaced. The scripts directory contains the HTTP clients used in this run. The servers used a 10-second file TTL and a 2-second sweep interval. The video client also checked synchronous generation. Image jobs covered both omitted and explicit b64_json for n=1 and n=2. All six PNGs decoded successfully. Status and list entries excluded image data. See image/b64_json_explicit_n2.json for a two-image download.

Tested revision [1ba954d6](https://github.com/vcdlk/vllm-omni/commit/1ba954d694ff829b2551de223655eedb16999542)

[Download all test evidence](./async-media-e2e-1ba954d6.zip)

| Modality | Client log | Server log | Report |
| --- | --- | --- | --- |
| Image | [Client](image/client.log) | [Server](image/server.log) | [Report](image/report.json) |
| Speech | [Client](speech/client.log) | [Server](speech/server.log) | [Report](speech/report.json) |
| Video | [Client](video/client.log) | [Server](video/server.log) | [Report](video/report.json) |
