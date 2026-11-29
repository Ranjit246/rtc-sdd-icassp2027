#!/usr/bin/env bash
# =============================================================================
#  RTC-SDD — experiment runner
#  Edit the block below, then: ./run_exp1.sh
#  Or run a preset:  CONFIG=configs/exp3.env ./run_exp1.sh
#  (a preset only sets defaults; anything you put on the command line still wins)
#  Trains → scores the progress set → writes a validated submission.zip
# =============================================================================

# ---- paths ------------------------------------------------------------------
ROOT=${ROOT:-/mnt/rtc-sdd}                 # where data/, exp/, envs/ live
PROJECT=${PROJECT:-$ROOT/project}          # this repo
PY=${PY:-$ROOT/envs/sdd/bin/python}
DATA=$ROOT/data/rtcfake/data

# ---- preset (after ROOT so presets can use it; before the defaults below) ---
if [ -n "${CONFIG:-}" ]; then
  CONFIG=$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")
  [ -f "$CONFIG" ] || { echo "CONFIG=$CONFIG not found" >&2; exit 1; }
  # shellcheck disable=SC1090
  . "$CONFIG"
fi

# ---- experiment -------------------------------------------------------------
EXP=${EXP:-exp1_mamba}
BACKEND=${BACKEND:-mamba}                  # mamba (= XLSR-MamBo) | aasist
MAMBO=${MAMBO:-mambo3}                     # mambo1..4; mambo3 = the paper's best
LAYERS=${LAYERS:-24}                       # 24 = last of 24 | last | 1-24 = all, learned weights
HF_MODEL=${HF_MODEL:-facebook/wav2vec2-xls-r-300m}   # xls-r-300m | xls-r-1b | utter-project/mHuBERT-147
GRAD_CKPT=${GRAD_CKPT:-0}                  # 1 = gradient checkpointing (XLS-R-1B needs it)

# ---- optimisation -----------------------------------------------------------
LR=${LR:-8e-6}                             # encoder
HEAD_LR=${HEAD_LR:-8e-4}                   # randomly-initialised head
WD=${WD:-1e-4}
BATCH=${BATCH:-16}                         # micro-batch per step
ACCUM=${ACCUM:-1}                          # effective batch = BATCH x ACCUM (LR is tuned for 128)
EPOCHS=${EPOCHS:-100}
PATIENCE=${PATIENCE:-10}
SCHEDULE=${SCHEDULE:-cosine}
GPU_MEM=${GPU_MEM:-22}                     # cap, GiB

# ---- data -------------------------------------------------------------------
# bucket mix: offline-bonafide, online-bonafide, offline-spoof, online-spoof
# 0.35/0.15/0.35/0.15 => 50/50 bonafide:spoof and 70/30 noisy:clean, no clip discarded
BUCKET_MIX=${BUCKET_MIX:-0.35,0.15,0.35,0.15}
SIM_PROB=${SIM_PROB:-1.0}                  # 1.0: every offline draw IS the noisy bucket
RAWBOOST=${RAWBOOST:-5}
# The live simulator + CPU RawBoost saturate 26 cores and leave the GPU idle half the time.
# SIM_CACHE: augment/prerender_sim.py output (set SIM_CACHE= to simulate live).
# GPU_RAWBOOST=1: draw RawBoost filters in the loader, filter the batch on the GPU.
SIM_CACHE=${SIM_CACHE-$ROOT/data/sim_cache}
GPU_RAWBOOST=${GPU_RAWBOOST:-1}
CLASS_WEIGHT=${CLASS_WEIGHT:-0.5,0.5}      # uniform; the sampler handles the imbalance
# Dev split (exp3): extra PROTOCOL:SPLIT training sources and PCL pairs, and the held-out
# manifest used for selection + threshold. Made by scripts/make_dev_split.py.
EXTRA_TRAIN=${EXTRA_TRAIN:-}
EXTRA_PAIRS=${EXTRA_PAIRS:-}
VAL_MANIFEST=${VAL_MANIFEST:-$ROOT/data/noisy_dev/manifest.csv}

# ---- loss -------------------------------------------------------------------
COND_WEIGHT=${COND_WEIGHT:-0.3}
LABEL_SMOOTH=${LABEL_SMOOTH:-0.0}          # 0.1 if the best threshold pins near 1.0 / ECE climbs
THR_SEARCH=${THR_SEARCH:-midpoints}       # dev threshold search: midpoints | uniform (pre-exp2 runs)
PCL_WEIGHT=${PCL_WEIGHT:-0.3}
PCL_EVERY=${PCL_EVERY:-3}

# ---- inference --------------------------------------------------------------
CHUNKS=${CHUNKS:-3}                        # whole-utterance scoring; +7.45 clean measured
WORKERS=${WORKERS:-8}
# steps count micro-batches, so keep validation at the same DATA cadence as exp1
# (1500 steps x 128 clips) whatever BATCH is -- otherwise patience burns faster
VAL_EVERY=${VAL_EVERY:-$(( 1500 * 128 / BATCH ))}
CKPT_EVERY=${CKPT_EVERY:-$(( 2 * VAL_EVERY ))}
VAL_LIMIT=${VAL_LIMIT:-2000}

# =============================================================================
set -euo pipefail
export HF_HOME=${HF_HOME:-$ROOT/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export THR_SEARCH                          # train AND dev-eval must search the same way
export PYTHONUNBUFFERED=1                  # so tail -f shows progress lines as they happen
cd "$PROJECT"

# ---- logging ----------------------------------------------------------------
# Everything below is teed to one append-only log per experiment, so a --resume
# run continues the same file rather than starting a new one.
LOGDIR=${LOGDIR:-$ROOT/logs}
mkdir -p "$LOGDIR"
LOG=$LOGDIR/${LOG_NAME:-$EXP}.log
exec > >(tee -a "$LOG") 2>&1
echo "[log] $LOG   (watch with:  tail -f $LOG)"

OUT=$ROOT/exp/$EXP
# STAGES picks what runs (1 train, 2 dev eval, 3 score progress, 4 package). CKPT and
# SUBMIT_DIR let stages 2-4 score any checkpoint into their own folder, e.g. a mid-run
# snapshot (scripts/snapshot_submit.sh) without touching the final submission.
STAGES=${STAGES:-1,2,3,4}
CKPT=${CKPT:-$OUT/best.pt}
SUBMIT_DIR=${SUBMIT_DIR:-$OUT}
mkdir -p "$SUBMIT_DIR"
stage() { [[ ",$STAGES," == *",$1,"* ]]; }
echo "=========================================================="
echo " Exp      : $EXP${CONFIG:+   (preset $CONFIG)}"
echo " Backend  : $BACKEND${BACKEND:+/}$([ "$BACKEND" = mamba ] && echo "$MAMBO")   layers $LAYERS"
echo " LR       : encoder $LR / head $HEAD_LR, $SCHEDULE, $EPOCHS ep (patience $PATIENCE)"
echo " Encoder  : $HF_MODEL$([ "$GRAD_CKPT" = 1 ] && echo '  (grad-ckpt)')"
echo " Batch    : $BATCH x accum $ACCUM = $((BATCH * ACCUM))     GPU cap ${GPU_MEM}G"
echo " Val      : $VAL_MANIFEST  every $VAL_EVERY steps"
[ -n "$EXTRA_TRAIN" ] && echo " +Train   : $EXTRA_TRAIN"
[ -n "$EXTRA_PAIRS" ] && echo " +Pairs   : $EXTRA_PAIRS"
echo " Data     : mix $BUCKET_MIX, sim_prob $SIM_PROB, rawboost $RAWBOOST$([ "$GPU_RAWBOOST" = 1 ] && echo ' (gpu)')"
echo " Sim cache: ${SIM_CACHE:-none (live simulation)}"
echo " Thr grid : $THR_SEARCH"
echo " Loss     : CE(ls ${LABEL_SMOOTH}) + ${COND_WEIGHT}*cond + ${PCL_WEIGHT}*PCL (every $PCL_EVERY)"
echo " Out      : $OUT"
echo " Log      : $LOG"
[ "$STAGES" != "1,2,3,4" ] && echo " Stages   : $STAGES   ckpt $CKPT -> $SUBMIT_DIR"
echo "=========================================================="

# ---- 1. train (resumes automatically from last.pt) --------------------------
if stage 1; then
FAST=()
[ -n "$SIM_CACHE" ] && FAST+=(--sim-cache "$SIM_CACHE")
[ "$GPU_RAWBOOST" = 1 ] && FAST+=(--gpu-rawboost)
[ "$GRAD_CKPT" = 1 ] && FAST+=(--grad-ckpt)
[ -n "$EXTRA_TRAIN" ] && FAST+=(--extra-train "$EXTRA_TRAIN")
[ -n "$EXTRA_PAIRS" ] && FAST+=(--extra-pairs "$EXTRA_PAIRS")
"$PY" src/train.py --exp "$EXP" "${FAST[@]}" \
  --backend "$BACKEND" --mambo-variant "$MAMBO" --layers "$LAYERS" --hf-name "$HF_MODEL" \
  --val-manifest "$VAL_MANIFEST" --accum "$ACCUM" \
  --condition-head --cond-weight "$COND_WEIGHT" --label-smoothing "$LABEL_SMOOTH" \
  --pcl-weight "$PCL_WEIGHT" --pcl-every "$PCL_EVERY" \
  --bucket-mix "$BUCKET_MIX" --sim-prob "$SIM_PROB" \
  --rawboost "$RAWBOOST" --class-weight "$CLASS_WEIGHT" \
  --lr "$LR" --head-lr "$HEAD_LR" --wd "$WD" \
  --schedule "$SCHEDULE" --batch-size "$BATCH" \
  --epochs "$EPOCHS" --patience "$PATIENCE" \
  --val-every "$VAL_EVERY" --val-limit "$VAL_LIMIT" \
  --workers "$WORKERS" --gpu-mem-gb "$GPU_MEM" \
  --resume --ckpt-every "$CKPT_EVERY"
fi

# ---- 2. full-dev evaluation: single vs oracle vs predicted per-condition ----
if stage 2; then
echo; echo "=== full dev evaluation ==="
"$PY" src/eval_full.py --ckpt "$CKPT" \
  --backend "$BACKEND" --mambo-variant "$MAMBO" --layers "$LAYERS" --condition-head \
  --hf-name "$HF_MODEL" --manifest "$VAL_MANIFEST" \
  --chunks "$CHUNKS" --gpu-mem-gb "$GPU_MEM" \
  --save-thresholds "$SUBMIT_DIR/thresholds.json"
fi

# ---- 3. score the progress set ---------------------------------------------
if stage 3; then
echo; echo "=== scoring progress set ==="
"$PY" src/infer.py --ckpt "$CKPT" \
  --backend "$BACKEND" --mambo-variant "$MAMBO" --layers "$LAYERS" --condition-head \
  --hf-name "$HF_MODEL" \
  --protocol "$DATA/progress.txt" \
  --audio-root "$DATA/wav/progress" \
  --out "$SUBMIT_DIR/progress_scores.txt" \
  --chunks "$CHUNKS" --workers "$WORKERS" --gpu-mem-gb "$GPU_MEM"
fi

# ---- 4. validate + package --------------------------------------------------
if stage 4; then
echo; echo "=== packaging ==="
"$PY" scripts/make_submission.py \
  --scores "$SUBMIT_DIR/progress_scores.txt" \
  --protocol "$DATA/progress.txt" \
  --out "$SUBMIT_DIR/submission.zip"
fi

echo; echo "DONE -> $SUBMIT_DIR/submission.zip  (stages $STAGES)"
echo "provenance: $OUT/config.json  |  reproduce: $OUT/reproduce.sh"
echo "log       : $LOG"
