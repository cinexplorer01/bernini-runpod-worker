"""
RunPod Serverless handler for the **Bernini** lane (cineai).

Bernini is a DIFFUSERS model (字节 bytedance/Bernini — Bernini-R-1.3B-Diffusers,
built on Wan2.x). There is NO ComfyUI-Bernini node pack, so this worker is a thin
RunPod handler that calls Bernini's diffusers pipeline DIRECTLY. cineai sends
SEMANTIC params (see src/lib/bernini-client.ts), never a ComfyUI graph.

Lifecycle (RunPod Job API, driven by cineai):
    POST {endpoint}/run        → enqueue this handler            (async)
    GET  {endpoint}/status/{id}→ IN_QUEUE|IN_PROGRESS|COMPLETED|FAILED

Handler contract — see sidecars/bernini/README.md (the authority):

    input  = {
      "mode": "reference",                     # reference(P0); composite/edit are P1 (rejected)
      "prompt": "<english prompt>",
      "images": [{"name": "ref0.png", "image": "<base64>"}],
      "source_video": null,                    # mode=edit only (P1)
      "params": {"width": 720, "height": 1280, "steps": 30, "seed": 42},
      "watermark": false,                      # real-person → true → burn visible「AI 生成」
      "filename_prefix": "bernini-ab12cd34"
    }
    output = {
      "video_url": "https://<r2-public>/<filename_prefix>.mp4",   # REQUIRED (R2 url, never base64)
      "seed": 42, "duration_sec": 5, "width": 720, "height": 1280,
      "render_sec": 412.3, "peak_vram_mb": 14665, "watermarked": false
    }

Non-negotiables (legal / 合规, encoded here at the render layer):
  * watermark === true → burn a VISIBLE「AI 生成」label into the mp4. If the burn
    fails for ANY reason the job FAILS (raise) — 绝不输出无标识真人成片.《标识办法》
    2025-09-01 法定;manifest 单独不够,必须像素级烧字.
  * ephemeral → every decoded reference, intermediate, and the final mp4 live in a
    per-job /tmp scratch dir that is wiped in `finally` AFTER R2 upload. Nothing is
    written to the (read-only) weights volume. No biometric input/output is retained
    on the rented pod.

Errors raise → RunPod marks the job FAILED → cineai's pollBernini maps it to
{status:'error'} (fail-closed, never a silent unlabeled clip).

mode → Bernini guidance_mode (verified against bytedance/Bernini infer + r2v.json):
  reference / composite  → r2v_apg   (reference image(s) + prompt → video, NO source video)
  edit                   → v2v_apg   (source video + prompt; P1 — needs source staging)
"""

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
import traceback
import uuid
from datetime import timedelta
from pathlib import Path

# ── single-GPU distributed init ───────────────────────────────────────────────
# Bernini/VeOmni import torch.distributed on every inference path, including a
# single GPU — initialise a 1-rank gloo group before importing the pipeline
# (mirrors bytedance/Bernini infer_single_gpu + bernini-5080/sidecar.py).
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("MASTER_ADDR", "localhost")
os.environ.setdefault("MASTER_PORT", "29501")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Keep any lazy HF lookups off the (read-only / quota'd) weights volume.
os.environ.setdefault("HF_HOME", "/tmp/hf")

import torch
import torch.distributed as dist
import runpod
import boto3
from botocore.config import Config as BotoConfig

# ── configuration (from the RunPod endpoint env — NEVER baked into the image) ──
WEIGHTS_DIR = os.environ.get("WEIGHTS_DIR", "/runpod-volume/Bernini-R-1.3B-Diffusers")
BERNINI_REPO = os.environ.get("BERNINI_REPO", "/opt/Bernini")
WATERMARK_BADGE = os.environ.get("WATERMARK_BADGE", "/opt/worker/ai-label-badge.png")

# Render defaults (overridable per-endpoint without a rebuild).
NUM_FRAMES = int(os.environ.get("BERNINI_NUM_FRAMES", "81"))      # ~5.06s @ 16fps
FPS = int(os.environ.get("BERNINI_FPS", "16"))
FLOW_SHIFT = float(os.environ.get("BERNINI_FLOW_SHIFT", "5.0"))
# Output canvas: honour the request's width/height (9:16 vertical is the whole
# point of this lane). The pipeline's OWN defaults are 832x480 LANDSCAPE, so we
# MUST pass width/height explicitly or vertical requests silently render landscape.
# Clamp the longest side so a huge request can't OOM the pod.
MAX_LONG_SIDE = int(os.environ.get("BERNINI_MAX_LONG_SIDE", "1280"))
# Reference-image preprocessing size (conditioning detail), independent of canvas.
MAX_IMAGE_SIZE = int(os.environ.get("BERNINI_MAX_IMAGE_SIZE", "1024"))

# R2 / S3 (Cloudflare R2) — set ONLY on the RunPod endpoint, never in cineai repo.
R2_ENDPOINT = os.environ.get("R2_ENDPOINT", "").rstrip("/")        # https://<acct>.r2.cloudflarestorage.com
R2_BUCKET = os.environ.get("R2_BUCKET", "")
R2_ACCESS_KEY_ID = os.environ.get("R2_ACCESS_KEY_ID", "")
R2_SECRET_ACCESS_KEY = os.environ.get("R2_SECRET_ACCESS_KEY", "")
R2_PUBLIC_BASE = os.environ.get("R2_PUBLIC_BASE", "").rstrip("/")  # public CDN base for video_url

# cineai mode → Bernini renderer guidance mode.
MODE_TO_GUIDANCE = {
    "reference": "r2v_apg",   # P0: reference image(s) + prompt → video
    "composite": "r2v_apg",   # P1: multi-image fusion → one subject (same call path)
    "edit": "v2v_apg",        # P1: source video + prompt
}
# P0 ships reference only (matches the contract scope). composite shares the
# r2v_apg path but isn't exposed yet; edit needs source-video staging.
P1_MODES = {"edit", "composite"}

dist.init_process_group(backend="gloo", init_method="env://", timeout=timedelta(seconds=120))
torch.cuda.set_device(0)


# ── pipeline: loaded ONCE at cold start, reused across warm invocations ────────
def _load_pipeline():
    if not os.path.isdir(WEIGHTS_DIR):
        raise RuntimeError(
            f"weights dir not found: {WEIGHTS_DIR} — attach the RunPod network volume "
            f"and place Bernini-R-1.3B-Diffusers there (or set WEIGHTS_DIR)."
        )
    import sys
    if BERNINI_REPO not in sys.path:
        sys.path.insert(0, BERNINI_REPO)
    from bernini.pipeline import BerniniRendererPipeline

    print(f"[bernini] loading pipeline from {WEIGHTS_DIR} ...", flush=True)
    t0 = time.time()
    pipe = BerniniRendererPipeline.from_pretrained(WEIGHTS_DIR, device="cuda")
    print(f"[bernini] pipeline ready in {time.time() - t0:.1f}s", flush=True)
    return pipe


PIPE = _load_pipeline()


# ── helpers ───────────────────────────────────────────────────────────────────
def _r2_client():
    missing = [
        k
        for k, v in {
            "R2_ENDPOINT": R2_ENDPOINT,
            "R2_BUCKET": R2_BUCKET,
            "R2_ACCESS_KEY_ID": R2_ACCESS_KEY_ID,
            "R2_SECRET_ACCESS_KEY": R2_SECRET_ACCESS_KEY,
            "R2_PUBLIC_BASE": R2_PUBLIC_BASE,
        }.items()
        if not v
    ]
    if missing:
        raise RuntimeError(f"R2 not configured (missing endpoint env: {', '.join(missing)})")
    if not R2_PUBLIC_BASE.startswith(("https://", "http://")):
        raise RuntimeError(
            f"R2_PUBLIC_BASE must be an absolute http(s) URL (the PUBLIC r2.dev/CDN host, "
            f"NOT the S3 endpoint) — got {R2_PUBLIC_BASE!r}"
        )
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        region_name="auto",
        config=BotoConfig(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
    )


def _ffprobe(path: str):
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "json", path,
        ]
    )
    data = json.loads(out)
    stream = (data.get("streams") or [{}])[0]
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    return int(stream.get("width") or 0), int(stream.get("height") or 0), dur


def _burn_watermark(src: str, dst: str, src_width: int):
    """Burn the visible「AI 生成」badge bottom-right, sized to ~20% of the ACTUAL
    video width so it stays legible at any resolution (portrait or landscape).
    Raise on ANY failure — a real-person clip must never leave the pod without
    the legally-required label."""
    if not os.path.isfile(WATERMARK_BADGE):
        raise RuntimeError(f"watermark badge missing in image: {WATERMARK_BADGE}")
    badge_w = max(120, round((src_width or 720) * 0.20))
    cmd = [
        "ffmpeg", "-y", "-i", src, "-i", WATERMARK_BADGE,
        "-filter_complex",
        # scale the badge to ~20% of the actual video width, pin bottom-right
        f"[1:v]scale={badge_w}:-1[wm];[0:v][wm]overlay=W-w-28:H-h-28:format=auto",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-movflags", "+faststart", "-an", dst,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not (os.path.isfile(dst) and os.path.getsize(dst) > 0):
        raise RuntimeError(f"watermark burn failed (rc={res.returncode}): {res.stderr[-1000:]}")


def _as_int(value, default: int) -> int:
    try:
        n = int(value)
        return n if n > 0 else default
    except (TypeError, ValueError):
        return default


def _clamp_dims(width: int, height: int, max_long: int, multiple: int = 16):
    """Keep the requested aspect ratio but cap the longest side, rounding both to a
    multiple of `multiple` (VAE stride safety)."""
    longest = max(width, height)
    if longest > max_long:
        s = max_long / longest
        width = int(round(width * s))
        height = int(round(height * s))
    width = max(multiple, (width // multiple) * multiple)
    height = max(multiple, (height // multiple) * multiple)
    return width, height


# ── handler ───────────────────────────────────────────────────────────────────
def handler(event):
    job_input = event.get("input") or {}

    mode = (job_input.get("mode") or "reference").strip()
    prompt = (job_input.get("prompt") or "").strip()
    images = job_input.get("images") or []
    params = job_input.get("params") or {}
    watermark = bool(job_input.get("watermark"))
    filename_prefix = (job_input.get("filename_prefix") or f"bernini-{uuid.uuid4().hex[:8]}").strip()

    # ── validate (raise → RunPod FAILED → cineai {status:'error'}) ──
    guidance = MODE_TO_GUIDANCE.get(mode)
    if guidance is None:
        raise ValueError(f"unsupported mode: {mode!r}")
    if mode in P1_MODES:
        raise ValueError(f"mode={mode!r} is P1 (not enabled in this worker build)")
    if not prompt:
        raise ValueError("prompt is required")
    if not images:
        raise ValueError(f"mode={mode!r} requires at least one reference image")

    width = _as_int(params.get("width"), 720)
    height = _as_int(params.get("height"), 1280)
    steps = _as_int(params.get("steps"), 30)
    seed = _as_int(params.get("seed"), 42)
    width, height = _clamp_dims(width, height, MAX_LONG_SIDE)

    # ── ephemeral per-job scratch (local disk, NOT the weights volume) ──
    work = Path(tempfile.mkdtemp(prefix="bernini-", dir="/tmp"))
    try:
        ref_paths = []
        for i, im in enumerate(images):
            data = im.get("image")
            if not data:
                continue
            name = Path(im.get("name") or f"ref{i}.png").name  # basename only (no traversal)
            p = work / name
            p.write_bytes(base64.b64decode(data))
            if p.stat().st_size == 0:
                raise ValueError(f"reference image {name} is empty")
            ref_paths.append(str(p))
        if not ref_paths:
            raise ValueError("no decodable reference images in payload")

        raw_out = str(work / f"{filename_prefix}.raw.mp4")

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        print(f"[bernini] {mode}→{guidance} | refs={len(ref_paths)} | "
              f"{width}x{height} {NUM_FRAMES}f steps={steps} seed={seed}", flush=True)
        PIPE(
            prompt=prompt,
            video=None,                       # r2v: no source video
            images=ref_paths,
            height=height,                    # honour requested canvas (else 832x480 landscape default)
            width=width,
            num_frames=NUM_FRAMES,
            max_image_size=MAX_IMAGE_SIZE,
            num_inference_steps=steps,
            guidance_mode=guidance,
            flow_shift=FLOW_SHIFT,
            seed=seed,
            fps=FPS,
            output_path=raw_out,
        )
        render_sec = time.time() - t0
        peak_vram_mb = torch.cuda.max_memory_allocated() // (1024 * 1024)
        if not (os.path.isfile(raw_out) and os.path.getsize(raw_out) > 0):
            raise RuntimeError("inference produced no output mp4")

        out_w, out_h, dur = _ffprobe(raw_out)

        # ── watermark: burn-or-fail (legally required for real-person output) ──
        final_path = raw_out
        if watermark:
            wm_out = str(work / f"{filename_prefix}.mp4")
            _burn_watermark(raw_out, wm_out, out_w)
            final_path = wm_out
            out_w, out_h, dur = _ffprobe(final_path)

        # ── upload to R2 (public url, never base64) ──
        key = f"{filename_prefix}.mp4"
        _r2_client().upload_file(
            final_path, R2_BUCKET, key,
            ExtraArgs={"ContentType": "video/mp4", "CacheControl": "public, max-age=31536000"},
        )
        video_url = f"{R2_PUBLIC_BASE}/{key}"  # R2_PUBLIC_BASE required + validated in _r2_client()

        return {
            "video_url": video_url,
            "seed": seed,
            "duration_sec": round(dur or (NUM_FRAMES / FPS), 2),
            "width": out_w,
            "height": out_h,
            "render_sec": round(render_sec, 1),
            "peak_vram_mb": peak_vram_mb,
            "watermarked": watermark,
        }
    except Exception as e:
        # Surface a clean message; the full traceback goes to the pod logs only.
        traceback.print_exc()
        raise RuntimeError(f"{type(e).__name__}: {e}") from e
    finally:
        # ephemeral: wipe decoded refs + intermediates + final (already uploaded).
        shutil.rmtree(work, ignore_errors=True)


runpod.serverless.start({"handler": handler})
