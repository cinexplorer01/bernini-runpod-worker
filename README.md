# Bernini RunPod Serverless worker (diffusers)

Thin RunPod handler that calls **bytedance/Bernini** diffusers inference directly
(`Bernini-R-1.3B-Diffusers`, Wan2.x). **No ComfyUI.** Contract authority:
[`../README.md`](../README.md) + `src/lib/bernini-client.ts`.

```
handler.py        RunPod serverless handler (load pipeline once → render → watermark → R2 → ephemeral wipe)
Dockerfile        CUDA 12.4 / py3.11, verified stack; weights NOT baked (mounted from network volume)
requirements.txt  worker-only deps (runpod, boto3) — Bernini's own deps come from /opt/Bernini/requirements.txt
ai-label-badge.png 「AI 生成」watermark, burned for real-person output (burn-or-fail)
spike-r2v.sh      GO/NO-GO gate: run reference (r2v_apg) inference once on the pod
build.sh          build + push (run ON the pod — edge uplink too slow for a 15GB push)
make-smoke.sh     build a real /run payload from an image + submit/poll the endpoint
```

## Contract (semantic — NOT a ComfyUI graph)

```jsonc
// input  (cineai → worker, event.input)
{ "mode":"reference", "prompt":"<english>", "images":[{"name":"ref0.png","image":"<base64>"}],
  "source_video":null, "params":{"width":720,"height":1280,"steps":30,"seed":42},
  "watermark":false, "filename_prefix":"bernini-ab12cd34" }
// output (worker → cineai)
{ "video_url":"https://<r2-public>/bernini-ab12cd34.mp4",
  "seed":42, "duration_sec":5, "width":720, "height":1280, "render_sec":...,"peak_vram_mb":...,"watermarked":false }
```

mode → Bernini guidance_mode: `reference`/`composite` → **`r2v_apg`** (ref images + prompt, no source video);
`edit` → `v2v_apg` (P1, needs source-video staging — not enabled in this build).

**Hard rules** (enforced in `handler.py`): video_url is an R2 url, never base64 · `watermark:true` ⇒ burn the
visible「AI 生成」label, and if the burn fails the **job fails** (never an unlabeled real-person clip) ·
ephemeral — every decoded ref / intermediate / final mp4 lives in a per-job `/tmp` dir wiped in `finally` after
upload; nothing is written to the (read-only) weights volume.

## Build (on the pod)

```bash
cd /opt/worker            # or wherever you scp'd this dir
docker login ghcr.io -u <user> --password-stdin   # (or Docker Hub)
./build.sh ghcr.io/<owner>/bernini-runpod:0.1.0
```

## Network volume — weights (the deploy bottleneck)

Weights are **mounted, not baked**. RunPod serverless mounts the endpoint's network volume at
**`/runpod-volume`**, so the worker expects:

```
/runpod-volume/Bernini-R-1.3B-Diffusers/{config.json,transformer,vae,text_encoder,tokenizer,scheduler,...}
```

→ `WEIGHTS_DIR=/runpod-volume/Bernini-R-1.3B-Diffusers` (default; override via endpoint env).

**Reuse the spike download:** `spike-r2v.sh` downloads the 27GB weights to the spike pod's
`/workspace/Bernini-R-1.3B-Diffusers` (= the `bernini-spike_volume` network volume, US-MO-1). After the
spike passes and the pod is stopped, **attach that same volume to the Serverless Endpoint** — the weights are
already there at `/runpod-volume/Bernini-R-1.3B-Diffusers`. The separate `bernini-weights-mo1` and the empty
US-TX-3 volume are then redundant and can be deleted.

## Serverless Endpoint env (set on RunPod — NEVER in the cineai repo)

| var | example | note |
|---|---|---|
| `WEIGHTS_DIR` | `/runpod-volume/Bernini-R-1.3B-Diffusers` | matches the network-volume layout above |
| `R2_ENDPOINT` | `https://<acct>.r2.cloudflarestorage.com` | Cloudflare R2 S3 endpoint |
| `R2_BUCKET` | `cineai-bernini` | output bucket |
| `R2_ACCESS_KEY_ID` | … | R2 API token (S3) |
| `R2_SECRET_ACCESS_KEY` | … | R2 API token (S3) |
| `R2_PUBLIC_BASE` | `https://media.<domain>` or the bucket's `*.r2.dev` URL | **required** — public base for `video_url` (NOT the S3 endpoint; worker fails fast if unset/non-http) |
| `BERNINI_MAX_LONG_SIDE` | `1280` | output-canvas longest-side cap (lower it, no rebuild, if 1.3B@720p degrades) |
| `BERNINI_MAX_IMAGE_SIZE` | `1024` | reference-image preprocessing size (conditioning detail) |

GPU: **H100 80GB**. Recommend container disk ≥ 30GB, 1 worker for P0, idle timeout a few minutes
(cold start is minutes — cineai's async poll absorbs it).

## Smoke (after the endpoint exists)

```bash
./make-smoke.sh /opt/Bernini/assets/testcases/r2v/source_img0.png <ENDPOINT_ID> <API_KEY>
# submits a 480x854 reference job and polls to COMPLETED; prints output.video_url + end-to-end seconds.
```

Record the end-to-end seconds (incl. cold start) → calibrates `BERNINI_CREDITS` on the cineai side.
