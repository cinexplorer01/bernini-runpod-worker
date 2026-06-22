#!/usr/bin/env bash
# Build + push the Bernini RunPod Serverless worker image.
#
# RUN THIS ON THE H100 POD (datacenter bandwidth). The edge box uplink is
# ~0.7 MB/s — pushing a ~15GB CUDA image from there would take hours.
#
#   # on the pod, in this worker dir:
#   docker login <registry>            # GHCR: echo $TOKEN | docker login ghcr.io -u <user> --password-stdin
#   ./build.sh <registry>/<name>:<tag>
#
# Then send the pushed image name back to the edge-box Claude to forward to
# Chrome Claude for the Serverless Endpoint config.
set -euo pipefail
IMAGE="${1:?usage: build.sh <registry/name:tag> [BERNINI_REF]}"
BERNINI_REF="${2:-ed504e3}"

echo "[build] $IMAGE  (BERNINI_REF=$BERNINI_REF)"
docker build --build-arg BERNINI_REF="$BERNINI_REF" -t "$IMAGE" .
docker push "$IMAGE"
echo "[build] pushed: $IMAGE"
