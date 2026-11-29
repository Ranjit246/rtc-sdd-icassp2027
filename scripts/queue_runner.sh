#!/usr/bin/env bash
# Run queued experiments as GPU slots free up.
#
# The box is shared and memory has been the binding constraint all day (one OOM already
# from launching two 22 GB runs while other users held 50 GB). This waits for both a
# process slot and real free memory before starting anything.
set -u
ROOT=/mnt/rtc-sdd
PY=$ROOT/envs/sdd/bin/python
QUEUE=$ROOT/queue.txt          # one experiment per line: "<name>|<args>"
MAX_OURS=${MAX_OURS:-3}        # our concurrent training runs
MIN_FREE_MB=${MIN_FREE_MB:-13000}

log() { echo "[$(date +%H:%M:%S)] $*"; }

while :; do
  [ -s "$QUEUE" ] || { log "queue empty, exiting"; break; }
  # count DISTINCT experiments, not processes: dataloader workers share the parent's
  # cmdline, so pgrep -c counted ~10 per run and the queue never launched anything.
  ours=$(pgrep -af "src/train.py" | grep -oE "\-\-exp [^ ]+" | sort -u | wc -l | tr -d " ")
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
  free=$((total - used))
  if [ "$ours" -lt "$MAX_OURS" ] && [ "$free" -gt "$MIN_FREE_MB" ]; then
    line=$(head -1 "$QUEUE"); sed -i 1d "$QUEUE"
    name="${line%%|*}"; args="${line#*|}"
    log "launching $name (ours=$ours, free=${free}MB)"
    cd $ROOT/project
    nohup env HF_HOME=$ROOT/hf nice -n 5 $PY src/train.py --exp "$name" $args \
      > $ROOT/logs/${name}.log 2>&1 &
    sleep 120     # let it allocate before considering the next
  else
    sleep 60
  fi
done
