#!/usr/bin/env bash
# Start an experiment once setup + exp3 prep have finished, after checking the dev split.
#   tmux new -d -s exp3 'CONFIG=configs/exp3.env bash scripts/launch_when_ready.sh'
# Blocks the launch if setup/prep failed, or if the split's platform check finds a platform
# clearly under/over-held-out. An INCONCLUSIVE platform check (proxy cannot separate
# platforms) does not block: the split then rests on random assignment, as designed.
set -uo pipefail
ROOT=${ROOT:-/mnt/rtc-sdd}
CONFIG=${CONFIG:?set CONFIG, e.g. configs/exp3.env}
PY=${PY:-$ROOT/envs/sdd/bin/python}
L=$ROOT/logs
say() { echo "[$(date '+%a %H:%M')] $*"; }
cd "$ROOT/project"
say "waiting for setup ($L/setup_data.log) and exp3 prep ($L/prep_exp3.log)"
until grep -q '^EXIT=' "$L/prep_exp3.log" 2>/dev/null; do sleep 60; done
for f in setup_data prep_exp3; do
  grep -q '^EXIT=0' "$L/$f.log" || { say "$f FAILED -- not launching"; tail -5 "$L/$f.log"; exit 1; }
done
say "setup + prep done; checking the dev split's platform balance"
"$PY" scripts/check_split_platforms.py --jobs "$(nproc)"
rc=$?
[ "$rc" -eq 2 ] && { say "platform check: IMBALANCED -- not launching (re-split, then relaunch)"; exit 2; }
[ "$rc" -ne 0 ] && { say "platform check crashed (rc $rc) -- not launching"; exit 1; }
say "launching: CONFIG=$CONFIG ./run_exp1.sh"
CONFIG=$CONFIG ./run_exp1.sh
say "run exited with status $?"
