#!/usr/bin/env bash
# Wait until nobody else is on the GPU, then run scripts/probe_encoders.py (~5-10 min).
# Never shares the card: a probe allocating 60+ GiB next to someone else's job could
# OOM it. Run in tmux:  tmux new -d -s probe 'bash scripts/probe_encoders.sh'
set -uo pipefail
ROOT=${ROOT:-/mnt/rtc-sdd}
PY=${PY:-$ROOT/envs/sdd/bin/python}
FREE_GIB=${FREE_GIB:-75}
LOG=$ROOT/logs/probe_encoders.log
cd "$ROOT/project"
export HF_HOME=$ROOT/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
say() { echo "[$(date '+%a %H:%M')] $*" | tee -a "$LOG"; }
say "waiting for an idle GPU (no other processes, >= ${FREE_GIB} GiB free)"
while :; do
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  free=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
  [ "$apps" -eq 0 ] && [ "$free" -ge "$FREE_GIB" ] && break
  sleep 120
done
say "GPU idle ($free GiB free) -- probing"
"$PY" scripts/probe_encoders.py "$@" 2>&1 | grep -v -E "Warning|warn\(" | tee -a "$LOG"
say "probe finished"
