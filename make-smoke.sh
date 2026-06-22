#!/usr/bin/env bash
# Build a real /run smoke payload from a local reference image, then (optionally)
# submit it to the RunPod Serverless endpoint and poll to COMPLETED.
#
#   ./make-smoke.sh ref.png                       # → smoke.payload.json
#   ./make-smoke.sh ref.png <ENDPOINT_ID> <KEY>   # also submits + polls
#
# reference mode requires ≥1 image, so an empty-images payload will (correctly)
# fail — pass a real PNG/JPG. On the pod you can reuse a bundled ref, e.g.
#   ./make-smoke.sh /opt/Bernini/assets/testcases/r2v/source_img0.png $EID $KEY
set -euo pipefail
IMG="${1:?usage: make-smoke.sh <image> [ENDPOINT_ID] [API_KEY]}"
EID="${2:-}"
KEY="${3:-}"
B64=$(base64 -w0 "$IMG" 2>/dev/null || base64 "$IMG" | tr -d '\n')
NAME="ref0.$(echo "$IMG" | sed 's/.*\.//')"

cat > smoke.payload.json <<JSON
{"input":{"mode":"reference","prompt":"a calm portrait gently turning toward the camera, soft studio light, cinematic","images":[{"name":"$NAME","image":"$B64"}],"params":{"width":480,"height":854,"steps":20,"seed":1},"watermark":false,"filename_prefix":"smoke"}}
JSON
echo "[smoke] wrote smoke.payload.json ($(wc -c < smoke.payload.json) bytes)"

[ -z "$EID" ] && { echo "[smoke] no endpoint id — payload only."; exit 0; }

echo "[smoke] POST /run ..."
JOB=$(curl -s -X POST "https://api.runpod.ai/v2/$EID/run" \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  --data-binary @smoke.payload.json)
echo "$JOB"
ID=$(echo "$JOB" | sed -n 's/.*"id"[ :]*"\([^"]*\)".*/\1/p')
[ -z "$ID" ] && { echo "[smoke] no job id — check key/endpoint"; exit 1; }

echo "[smoke] polling status/$ID ..."
START=$(date +%s)
while :; do
  S=$(curl -s "https://api.runpod.ai/v2/$EID/status/$ID" -H "Authorization: Bearer $KEY")
  ST=$(echo "$S" | sed -n 's/.*"status"[ :]*"\([^"]*\)".*/\1/p')
  echo "  [$(($(date +%s)-START))s] $ST"
  case "$ST" in
    COMPLETED) echo "$S"; echo "[smoke] DONE in $(($(date +%s)-START))s (incl. cold start)"; break ;;
    FAILED|CANCELLED|TIMED_OUT) echo "$S"; echo "[smoke] job $ST"; exit 1 ;;
  esac
  sleep 10
done
