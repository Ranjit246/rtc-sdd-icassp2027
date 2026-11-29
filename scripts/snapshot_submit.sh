#!/usr/bin/env bash
# =============================================================================
#  Mid-run submission: pause a training run at a checkpoint, score the progress set
#  with its best.pt, package a submission, then resume training exactly where it was.
#
#    tmux new -d -s snap 'CONFIG=configs/exp3.env AT_STEP=66000 bash scripts/snapshot_submit.sh'
#
#  Why pause instead of scoring alongside: training fills the GPU (an L4 has ~1 GB
#  left), and a second process there can OOM the training run itself.
#
#  Safe by construction:
#   * it waits for the validation at AT_STEP AND for last.pt to be rewritten after it,
#     so stopping there loses no training (resume continues from that exact step)
#   * it never kills anything unless that validation has been seen
#   * output goes to $OUT/snapshot_step<best>/, never over the final submission.zip
#   * training resumes even if scoring fails -- the snapshot is optional, the run is not
# =============================================================================
set -uo pipefail
ROOT=${ROOT:-/mnt/rtc-sdd}
CONFIG=${CONFIG:?set CONFIG, e.g. configs/exp3.env}
AT_STEP=${AT_STEP:?set AT_STEP to a validation step, e.g. 66000}
PY=${PY:-$ROOT/envs/sdd/bin/python}
cd "$ROOT/project"
EXP=$(env -u EXP bash -c 'ROOT='"$ROOT"'; . '"$CONFIG"' >/dev/null 2>&1; echo "$EXP"')
LOG=$ROOT/logs/$EXP.log
OUT=$ROOT/exp/$EXP
say() { echo "[$(date '+%a %H:%M:%S')] $*"; }

say "exp $EXP: waiting for the validation at step $AT_STEP"
until grep -q "\[val step $AT_STEP\] clean" "$LOG" 2>/dev/null; do sleep 30; done
t_val=$(date +%s)
say "validation $AT_STEP seen; waiting for last.pt to be rewritten after it"
until [ -f "$OUT/last.pt" ] && [ "$(stat -c %Y "$OUT/last.pt")" -ge "$t_val" ]; do sleep 10; done
sleep 20                                         # let the write+rename settle

pid=$(pgrep -f "src/train.py --exp $EXP " | head -1)
if [ -n "$pid" ]; then
  say "stopping training (pid $pid) -- resume will continue from step $AT_STEP"
  kill -TERM "$pid"
  for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 5; done
  kill -0 "$pid" 2>/dev/null && { say "still alive, SIGKILL"; kill -KILL "$pid"; }
fi
for _ in $(seq 60); do                           # wait for the GPU to be released
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" -eq 0 ] && break
  sleep 5
done

best_step=$("$PY" -c "import torch; print(torch.load('$OUT/best.pt', map_location='cpu', weights_only=False).get('step'))" 2>/dev/null)
SNAP=$OUT/snapshot_step${best_step:-unknown}
say "scoring best.pt (step $best_step) -> $SNAP"
CONFIG=$CONFIG STAGES=2,3,4 CKPT="$OUT/best.pt" SUBMIT_DIR="$SNAP" LOG_NAME="$EXP.snapshot" \
  ./run_exp1.sh
rc=$?
[ "$rc" -eq 0 ] && say "snapshot ready: $SNAP/submission.zip" || say "snapshot FAILED (rc $rc) -- resuming training anyway"

say "resuming training"
CONFIG=$CONFIG ./run_exp1.sh
say "run exited with status $?"
