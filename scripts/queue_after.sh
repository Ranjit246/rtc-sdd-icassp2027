#!/usr/bin/env bash
# =============================================================================
#  Queue the next experiment behind a running one -- never interrupts it.
#
#  Waits for the WHOLE previous run_exp1.sh to exit (train -> dev eval -> progress
#  scoring -> packaging, so its submission.zip exists and the GPU is free), then
#  checks the over-confidence condition on the previous run's BEST checkpoint
#  (dev validation only -- never progress/eval data), and launches the next run
#  only if the condition holds.
#
#  Run inside its own tmux session so it survives SSH drops:
#     tmux new -d -s queue 'bash scripts/queue_after.sh'
# =============================================================================

# ---- what to wait for ------------------------------------------------------
ROOT=${ROOT:-/mnt/rtc-sdd}
PREV_EXP=${PREV_EXP:-exp1_mambo3}
PREV_PID=${PREV_PID:?set PREV_PID to the running run_exp1.sh pid}

# ---- the condition: launch only if the previous best looks over-confident ---
THR_MIN=${THR_MIN:-0.98}       # best threshold at/above this = scores pinned near 1.0
ECE_MIN=${ECE_MIN:-0.10}       # or ECE at/above this = badly calibrated

# ---- what to launch ----------------------------------------------------------
NEXT_ENV=${NEXT_ENV:-"EXP=exp2_mambo3_ls01 BATCH=128 WORKERS=26 GPU_MEM=76 LABEL_SMOOTH=0.1"}
GPU_FREE_GIB=${GPU_FREE_GIB:-70}   # also wait until this much GPU memory is free

# =============================================================================
set -uo pipefail
cd "$ROOT/project"
LOG=$ROOT/logs/$PREV_EXP.log
say() { echo "[$(date '+%a %H:%M:%S')] $*"; }

say "waiting for $PREV_EXP (pid $PREV_PID) to finish; will not interrupt it"
while kill -0 "$PREV_PID" 2>/dev/null; do sleep 60; done
say "$PREV_EXP pipeline exited"
grep -q "^DONE ->" "$LOG" && say "it finished cleanly (submission packaged)" \
                          || say "WARNING: no 'DONE ->' in $LOG -- it stopped before packaging"
grep -E "early stop" "$LOG" | tail -1

# The best checkpoint's validation: the plain [val step N] line right before the last
# 'saved best'. It carries both ECE and the best threshold.
VAL=$(grep -E "^\s+\[val step [0-9]+\] clean .* ece |saved best" "$LOG" \
      | grep -B1 "saved best" | grep "ece" | tail -1)
if [ -z "$VAL" ]; then say "no saved-best validation found -- not launching"; exit 1; fi
ECE=$(sed -E 's/.* ece ([0-9.]+).*/\1/' <<<"$VAL")
THR=$(sed -E 's/.*best-threshold ([0-9.]+).*/\1/' <<<"$VAL")
say "previous best: $VAL"
say "condition: thr $THR >= $THR_MIN  or  ece $ECE >= $ECE_MIN"

if awk -v t="$THR" -v e="$ECE" -v tm="$THR_MIN" -v em="$ECE_MIN" \
       'BEGIN{exit !(t>=tm || e>=em)}'; then
  say "condition MET -> over-confident; launching the label-smoothing run"
else
  say "condition NOT met -> calibration is fine, label smoothing not indicated; stopping"
  exit 0
fi

while :; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$((free / 1024))" -ge "$GPU_FREE_GIB" ] && break
  say "GPU has $((free / 1024)) GiB free, need $GPU_FREE_GIB -- waiting"; sleep 120
done

say "starting: $NEXT_ENV ./run_exp1.sh"
env $NEXT_ENV ./run_exp1.sh
say "next run exited with status $?"
