# Bernini RunPod Serverless worker — diffusers (NOT ComfyUI).
#
# Mirrors the 2026-06-19 spike-verified env. Weights are NOT baked in — mount the
# RunPod network volume at /runpod-volume (see README.md). BUILD THIS ON THE H100
# POD: the edge box uplink is ~0.7 MB/s, so pushing a ~15GB image from there would
# take hours; the datacenter pod pushes in minutes.
# devel (not runtime) base: provides nvcc so flash-attn can fall back to a source
# build if no prebuilt GitHub-release wheel matches the torch/abi combo.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3.11-venv python3.11-dev python3-pip \
      git ffmpeg ca-certificates curl && \
    rm -rf /var/lib/apt/lists/* && \
    update-alternatives --install /usr/bin/python  python  /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 && \
    python -m pip install --upgrade pip wheel

# ── Bernini source (pinned to the spike-verified commit) ──────────────────────
ARG BERNINI_REF=ed504e3
RUN git clone https://github.com/bytedance/Bernini.git /opt/Bernini && \
    (git -C /opt/Bernini checkout ${BERNINI_REF} || echo "ref ${BERNINI_REF} unavailable; default branch")

# ── verified stack (same order as spike-r2v.sh) ───────────────────────────────
# torch cu124 first so Bernini's requirements.txt doesn't resolve a CPU build.
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
# Bernini's deps EXCEPT flash-attn — flash-attn 2.8.3 has NO PyPI wheel, so pip
# would build its sdist under build isolation (torch invisible) and FAIL. Also drop
# gradio (demo-only; the renderer never imports it) to slim the image.
RUN grep -ivE '^(flash-attn|gradio)' /opt/Bernini/requirements.txt > /tmp/bernini-reqs.txt && \
    pip install -r /tmp/bernini-reqs.txt
RUN pip install diffusers==0.35.2 transformers==4.57.3 accelerate==0.34.2
RUN pip install --no-deps "veomni==0.1.10" || \
    pip install --no-deps git+https://github.com/ByteDance-Seed/VeOmni.git@v0.1.10
# flash-attn LAST, --no-build-isolation so its setup.py sees torch and pulls the
# matching prebuilt wheel from the project's GitHub releases (none on PyPI). Bernini
# imports flash_attn at load even on the R-only path, so it is REQUIRED, not optional.
RUN pip install flash-attn==2.8.3 --no-build-isolation

# ── worker-only deps (runpod handler + R2 upload) ─────────────────────────────
COPY requirements.txt /opt/worker/requirements.txt
RUN pip install -r /opt/worker/requirements.txt
# Guard: keep huggingface_hub <1.0 (transformers 4.57.3 requires it; a transitive
# bump to 1.x breaks the transformers import at load — bit the spike once).
RUN pip install "huggingface_hub>=0.34.0,<1.0"

COPY ai-label-badge.png /opt/worker/ai-label-badge.png
COPY handler.py        /opt/worker/handler.py

ENV WEIGHTS_DIR=/runpod-volume/Bernini-R-1.3B-Diffusers \
    BERNINI_REPO=/opt/Bernini \
    WATERMARK_BADGE=/opt/worker/ai-label-badge.png \
    PYTHONPATH=/opt/Bernini

WORKDIR /opt/worker
CMD ["python", "-u", "handler.py"]
