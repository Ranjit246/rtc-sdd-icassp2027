#!/usr/bin/env bash
# One-time prep for Exp-3 (configs/exp3.env): the dev split, and the dev-train offline
# clips added to the simulator cache. CPU only; safe to re-run (finished files are skipped).
set -euo pipefail
ROOT=${ROOT:-/mnt/rtc-sdd}
PY=${PY:-$ROOT/envs/sdd/bin/python}
JOBS=${JOBS:-$(nproc)}
cd "$ROOT/project"
"$PY" scripts/make_dev_split.py --frac "${FRAC:-0.7}" --seed "${SPLIT_SEED:-2027}"
# seed 1235, not the train cache's 1234: dev and train clip indices overlap, so the same
# seed would give dev clip i exactly train clip i's noise/codec draws
"$PY" augment/prerender_sim.py --protocol "$ROOT/data/dev_split/dev_train_label.txt" \
    --split dev --out "$ROOT/data/sim_cache" --variants 4 --seed 1235 --workers "$JOBS"
echo "exp3 prep done -> CONFIG=configs/exp3.env ./run_exp1.sh"
