#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Bernini reference-mode (r2v_apg) GO/NO-GO spike — run ON the RunPod H100 pod.
#
#   scp -P <port> -i ~/.ssh/id_ed25519 spike-r2v.sh root@<host>:/workspace/
#   ssh  -p <port> -i ~/.ssh/id_ed25519 root@<host> 'bash /workspace/spike-r2v.sh'
#
# Mirrors the 2026-06-19 verified env contract (torch 2.5.1+cu124 / diffusers
# 0.35.2 / transformers 4.57.3 / VeOmni --no-deps / flash-attn 2.8.3), but tests
# the one mode that was NOT covered then: r2v_apg (reference image(s)+prompt→video),
# which is cineai's mode:reference (P0). Idempotent — safe to re-run.
#
# Lessons baked in (2026-06-19): venv on LOCAL disk (network-FS .so dlopen fails);
# HF_HOME on /tmp (Xet chunk writes blow a network-vol quota); weights on the
# network volume (reused by the serverless endpoint, same region).
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail
log(){ echo "[spike $(date +%H:%M:%S)] $*"; }
fail(){ log "SPIKE_FAIL: $*"; exit 1; }

REPO=/opt/Bernini
VENV=/opt/bernini-venv
WEIGHTS=/workspace/Bernini-R-1.3B-Diffusers     # network vol → reused by serverless at /runpod-volume/...
OUT=/workspace/r2v_spike_out.mp4
export HF_HOME=/tmp/hf
export PYTHONIOENCODING=utf-8
export TOKENIZERS_PARALLELISM=false
mkdir -p /tmp/hf

log "GPU:"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || fail "no GPU"

# 1. Bernini source (pinned to the spike-verified commit; fall back to default) ─
if [ ! -d "$REPO/.git" ]; then
  log "cloning bytedance/Bernini ..."
  git clone https://github.com/bytedance/Bernini.git "$REPO" || fail "git clone"
fi
cd "$REPO" || fail "cd repo"
git checkout ed504e3 2>/dev/null || log "ed504e3 unavailable, staying on default branch"

# 2. venv on LOCAL container disk (NOT /workspace network FS) ──────────────────
if [ ! -x "$VENV/bin/python" ]; then
  (python3.11 -m venv "$VENV" || python3 -m venv "$VENV") || fail "venv create"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q -U pip wheel || fail "pip upgrade"
log "python: $(python --version 2>&1)"

# 3. verified stack (torch cu124 first so reqs don't pull a CPU build) ─────────
log "installing torch 2.5.1+cu124 ..."
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 || fail "torch install"
log "installing Bernini requirements (flash-attn stripped → installed separately) ..."
grep -ivE '^(flash-attn|gradio)' requirements.txt > /tmp/bernini-reqs.txt
pip install -q -r /tmp/bernini-reqs.txt || fail "requirements.txt"
pip install -q diffusers==0.35.2 transformers==4.57.3 accelerate==0.34.2 || fail "pin diffusers stack"
log "installing VeOmni (--no-deps) ..."
pip install -q --no-deps "veomni==0.1.10" || pip install -q --no-deps git+https://github.com/ByteDance-Seed/VeOmni.git@v0.1.10 || fail "veomni"
log "installing flash-attn 2.8.3 (--no-build-isolation → GitHub-release wheel; torch must be present) ..."
pip install -q flash-attn==2.8.3 --no-build-isolation || fail "flash-attn (required even for R-only; check torch/abi wheel match)"
# huggingface_hub MUST stay <1.0: transformers 4.57.3 requires <1.0, and hub 1.x
# also dropped the [cli] extra. Do NOT `-U` it — that pulls 1.x and breaks the import.
pip install -q "huggingface_hub>=0.34.0,<1.0" || fail "huggingface_hub"

# 4. weights → network volume (~27GB; reused by the serverless endpoint) ───────
if [ ! -f "$WEIGHTS/config.json" ]; then
  log "downloading ByteDance/Bernini-R-1.3B-Diffusers → $WEIGHTS ..."
  huggingface-cli download ByteDance/Bernini-R-1.3B-Diffusers --local-dir "$WEIGHTS" || fail "weight download"
fi
log "weights present: $(du -sh "$WEIGHTS" 2>/dev/null | cut -f1)"

# 5. THE GATE: r2v_apg reference inference (5 ref imgs + prompt → mp4) ─────────
log "running r2v_apg reference inference (bundled r2v.json) ..."
torchrun --standalone --nproc-per-node 1 infer_multi_gpu.py \
  --config "$WEIGHTS" --ulysses 1 \
  --case assets/testcases/r2v/r2v.json \
  --guidance_mode r2v_apg || fail "inference (check OOM / missing r2v node)"

RAW=assets/testcases/r2v/r2v_out.mp4
[ -f "$RAW" ] || fail "inference finished but no output mp4 at $RAW"
cp -f "$RAW" "$OUT"

log "RESULT — ffprobe:"
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate:format=duration \
  -of default=noprint_wrappers=1 "$OUT" 2>&1 || true
ls -la "$OUT"
log "SPIKE_OK — pull it back: scp root@<host>:$OUT ./"
