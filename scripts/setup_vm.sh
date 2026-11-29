#!/usr/bin/env bash
# =============================================================================
#  RTC-SDD — set up a fresh GPU VM, up to and including Exp-2
#
#  Rebuilds everything exp1_mambo3 / exp2_mambo3_ls01 needed: conda env with the exact
#  pip lock, the code, RTCFake, the non-speech noise corpora, the simulated noisy dev set,
#  the pre-rendered simulator cache and the XLS-R weights. Then verifies it all.
#
#  Usage (on the new VM):
#     export HF_TOKEN=hf_...          # account with RTCFake access approved (gated dataset)
#     export REPO_URL=https://github.com/<you>/<this-repo>.git
#     export GITHUB_TOKEN=ghp_...     # only if your fork is private and git has no other auth
#     curl -fsSL <raw url of this file> -o setup_vm.sh    # or scp it over
#     bash setup_vm.sh                # every step; safe to re-run, finished steps are skipped
#     STEPS="data noise" bash setup_vm.sh                 # just some steps
#
#  Takes roughly 1.5-2 h, mostly the downloads (~35 GB) and the pre-render (~30 min on
#  26 cores). Run it inside tmux so an SSH drop doesn't kill it.
# =============================================================================

# ---- where ------------------------------------------------------------------
# The code hardcodes /mnt/rtc-sdd (src/data.py, augment/*, the FFMPEG path in
# augment/rtc_chain.py), so ROOT must stay this unless those are changed too.
ROOT=${ROOT:-/mnt/rtc-sdd}
ENV_PREFIX=${ENV_PREFIX:-$ROOT/envs/sdd}
CONDA_DIR=${CONDA_DIR:-$ROOT/miniconda}

# ---- what -------------------------------------------------------------------
REPO_URL=${REPO_URL:-}                     # clone URL of this repository (needed by step: code)
GIT_REF=${GIT_REF:-main}                    # branch, tag or commit to check out
RTCFAKE_REPO=${RTCFAKE_REPO:-JunXueTech/RTCFake}
RTCFAKE_REV=${RTCFAKE_REV:-63b6818717579794896445247fc51ad364282e7e}   # what exp1/exp2 used
XLSR=${XLSR:-facebook/wav2vec2-xls-r-300m}
XLSR_REV=${XLSR_REV:-1a640f32ac3e39899438a2931f9924c02f080a54}       # what exp1/exp2 used
MUSAN_URL=${MUSAN_URL:-https://openslr.elda.org/resources/17/musan.tar.gz}
MUSAN_MIRROR=${MUSAN_MIRROR:-https://www.openslr.org/resources/17/musan.tar.gz}
ESC50_URL=${ESC50_URL:-https://github.com/karolpiczak/ESC-50/archive/master.zip}
MINICONDA_URL=${MINICONDA_URL:-https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh}

# ---- how --------------------------------------------------------------------
STEPS=${STEPS:-"preflight system conda code env data noise noisydev simcache weights verify"}
JOBS=${JOBS:-$(nproc)}                      # CPU workers for noisy-dev and pre-render
SIM_VARIANTS=${SIM_VARIANTS:-4}             # exp1/exp2 used 4 (seed 1234 -> identical files)
KEEP_TARBALLS=${KEEP_TARBALLS:-0}           # 1 keeps the 22 GB of RTCFake .tar.gz after extract
MIN_FREE_GB=${MIN_FREE_GB:-130}
SMOKE=${SMOKE:-1}                           # verify step: 60-step training smoke run on the GPU

# =============================================================================
set -euo pipefail
PY=$ENV_PREFIX/bin/python
PIP=$ENV_PREFIX/bin/pip
PROJECT=$ROOT/project
MARK=${MARK:-$ROOT/.setup}
export HF_HOME=$ROOT/hf

say()  { echo; echo "[$(date '+%H:%M:%S')] === $* ==="; }
die()  { echo "ERROR: $*" >&2; exit 1; }
done_() { mkdir -p "$MARK"; date > "$MARK/$1.done"; }
skip() { [ -f "$MARK/$1.done" ] && { echo "[skip] $1 already done ($(cat "$MARK/$1.done"))"; return 0; }; return 1; }
want() { [[ " $STEPS " == *" $1 "* ]]; }
fetch() {  # url out [mirror] -- resumable, and a finished file is never re-fetched
  [ -s "$2" ] && return 0
  curl -fL --retry 5 --retry-delay 10 -C - -o "$2.part" "$1" \
    || { [ -n "${3:-}" ] && curl -fL --retry 5 --retry-delay 10 -C - -o "$2.part" "$3"; }
  mv "$2.part" "$2"
}

# ---- preflight: GPU, disk, a writable ROOT -----------------------------------
if want preflight; then
  say "preflight"
  command -v nvidia-smi >/dev/null || die "no nvidia-smi: install the NVIDIA driver first"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  if [ ! -d "$ROOT" ]; then
    echo "creating $ROOT (sudo)"; sudo mkdir -p "$ROOT"; sudo chown "$(id -u):$(id -g)" "$ROOT"
  fi
  [ -w "$ROOT" ] || die "$ROOT is not writable by $(whoami)"
  free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
  echo "free on $ROOT: ${free} GB (need ~${MIN_FREE_GB} GB)"
  [ "$free" -ge "$MIN_FREE_GB" ] || die "not enough disk on $ROOT; mount a bigger disk there"
  echo "cpus: $(nproc)   ram: $(free -g | awk '/Mem:/{print $2}') GB"
fi

# ---- system packages ---------------------------------------------------------
if want system && ! skip system; then
  say "system packages"
  need=(); for c in git curl unzip tmux rsync; do command -v $c >/dev/null || need+=($c); done
  if [ ${#need[@]} -gt 0 ]; then sudo apt-get update -qq && sudo apt-get install -y -qq "${need[@]}"; fi
  done_ system
fi

# ---- miniconda ---------------------------------------------------------------
if want conda && ! skip conda; then
  say "miniconda -> $CONDA_DIR"
  if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    fetch "$MINICONDA_URL" "$ROOT/miniconda.sh"
    bash "$ROOT/miniconda.sh" -b -p "$CONDA_DIR"; rm -f "$ROOT/miniconda.sh"
  fi
  done_ conda
fi

# ---- code ----------------------------------------------------------------------
# A real clone (not the rsync the old box used), so train.py reads the commit from git.
if want code && ! skip code; then
  say "code -> $PROJECT ($GIT_REF)"
  if [ ! -d "$PROJECT/.git" ]; then
    [ -n "$REPO_URL" ] || die "set REPO_URL to the clone URL of this repository"
    url=$REPO_URL
    [ -n "${GITHUB_TOKEN:-}" ] && url=${REPO_URL/https:\/\//https://x-access-token:${GITHUB_TOKEN}@}
    git clone -q "$url" "$PROJECT"
    git -C "$PROJECT" remote set-url origin "$REPO_URL"     # never leave the token on disk
  fi
  git -C "$PROJECT" fetch -q origin
  git -C "$PROJECT" checkout -q "$GIT_REF"
  [ "$(git -C "$PROJECT" rev-parse --abbrev-ref HEAD)" = HEAD ] || git -C "$PROJECT" pull -q --ff-only
  echo "at $(git -C "$PROJECT" log --oneline -1)"
  bash "$PROJECT/scripts/fetch_baseline.sh"     # official baseline: fetched, not vendored
  done_ code
fi

# ---- python env: conda-forge python + ffmpeg, then the exact pip lock --------
if want env && ! skip env; then
  say "env -> $ENV_PREFIX"
  [ -f "$PROJECT/env/requirements-sdd.lock" ] || die "env needs the code checked out first (step: code)"
  [ -x "$PY" ] || "$CONDA_DIR/bin/conda" create -y -p "$ENV_PREFIX" --override-channels \
      -c conda-forge python=3.10.22 ffmpeg=9.0.2
  "$PIP" install -q --upgrade pip
  "$PIP" install -q torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  "$PIP" install -q --no-deps -r "$PROJECT/env/requirements-sdd.lock"
  # the simulator shells out to this exact ffmpeg; it needs libopus (Opus is the main codec)
  "$ENV_PREFIX/bin/ffmpeg" -hide_banner -encoders 2>/dev/null | grep -w libopus >/dev/null \
      || die "ffmpeg at $ENV_PREFIX/bin/ffmpeg has no libopus encoder"
  "$PY" - <<'PY'
import torch, mamba_ssm, causal_conv1d, transformers
assert torch.cuda.is_available(), "torch sees no GPU"
print(f"torch {torch.__version__}  cuda {torch.version.cuda}  gpu {torch.cuda.get_device_name(0)}")
print(f"mamba_ssm {mamba_ssm.__version__}  transformers {transformers.__version__}")
PY
  done_ env
fi

# ---- RTCFake (gated) -----------------------------------------------------------
if want data && ! skip data; then
  say "RTCFake $RTCFAKE_REV -> $ROOT/data/rtcfake"
  [ -n "${HF_TOKEN:-}" ] || die "export HF_TOKEN (an account approved for $RTCFAKE_REPO)"
  D=$ROOT/data/rtcfake
  "$PY" - "$RTCFAKE_REPO" "$RTCFAKE_REV" "$D" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1:]
snapshot_download(repo_id=repo, repo_type="dataset", revision=rev, local_dir=out,
                  token=os.environ["HF_TOKEN"], max_workers=8)
print("downloaded", out)
PY
  for s in train dev progress; do
    if [ ! -d "$D/data/wav/$s" ]; then
      echo "extracting $s.tar.gz"; tar -xzf "$D/data/wav/$s.tar.gz" -C "$D/data/wav"
    fi
  done
  # every protocol id must exist on disk, or training dies hours in
  "$PY" - "$D/data" <<'PY'
import os, sys
d = sys.argv[1]
for proto, split in [("train_label.txt", "train"), ("dev_label.txt", "dev"), ("progress.txt", "progress")]:
    ids = [l.split()[0] for l in open(f"{d}/{proto}") if l.strip()]
    miss = [u for u in ids if not os.path.exists(f"{d}/wav/{split}/{u}")]
    print(f"  {proto:16s} {len(ids):>7,} ids, {len(miss)} missing")
    assert not miss, f"{len(miss)} {split} files missing, e.g. {miss[:3]}"
PY
  [ "$KEEP_TARBALLS" = 1 ] || rm -f "$D"/data/wav/{train,dev,progress}.tar.gz
  done_ data
fi

# ---- noise corpora: ESC-50 + MUSAN noise/ and music/ only ----------------------
# RULES (FAQ Q7): augmentation data must be non-speech. musan/speech/ is never extracted;
# augment/acoustic.py additionally refuses to load anything under a speech/ directory.
if want noise && ! skip noise; then
  say "noise corpora -> $ROOT/data/noise"
  N=$ROOT/data/noise; mkdir -p "$N"
  if [ ! -d "$N/musan/noise" ]; then
    fetch "$MUSAN_URL" "$N/musan.tar.gz" "$MUSAN_MIRROR"
    tar -xzf "$N/musan.tar.gz" -C "$N" --exclude='musan/speech' --exclude='musan/speech/*'
    rm -f "$N/musan.tar.gz"
  fi
  [ ! -e "$N/musan/speech" ] || die "musan/speech present -- banned by FAQ Q7, remove it"
  if [ ! -d "$N/ESC-50-master" ]; then
    fetch "$ESC50_URL" "$N/esc50.zip"; unzip -q "$N/esc50.zip" -d "$N"; rm -f "$N/esc50.zip"
  fi
  nm=$(find "$N/musan/noise" -name '*.wav' | wc -l); nu=$(find "$N/musan/music" -name '*.wav' | wc -l)
  ne=$(find "$N/ESC-50-master/audio" -name '*.wav' | wc -l)
  echo "  musan noise $nm (expect 930)  music $nu (expect 660)  esc-50 $ne (expect 2000)"
  [ "$nm" = 930 ] && [ "$nu" = 660 ] && [ "$ne" = 2000 ] || die "noise corpus file counts are off"
  done_ noise
fi

# ---- simulated noisy dev (validation set; seeded per item -> identical) --------
if want noisydev && ! skip noisydev; then
  say "noisy dev -> $ROOT/data/noisy_dev"
  cd "$PROJECT"
  "$PY" scripts/make_noisy_dev.py --workers "$JOBS"
  n=$(( $(wc -l < "$ROOT/data/noisy_dev/manifest.csv") - 1 ))
  echo "  manifest rows: $n (expect 15204)"; [ "$n" = 15204 ] || die "noisy dev manifest incomplete"
  done_ noisydev
fi

# ---- pre-rendered simulator cache (seeded per clip+variant -> identical) -------
if want simcache && ! skip simcache; then
  say "simulator cache, $SIM_VARIANTS variants -> $ROOT/data/sim_cache (~30 min)"
  cd "$PROJECT"
  "$PY" augment/prerender_sim.py --out "$ROOT/data/sim_cache" --variants "$SIM_VARIANTS" \
      --workers "$JOBS" | tee "$ROOT/prerender_sim.log"
  grep -q '^\[prerender\] done' "$ROOT/prerender_sim.log" || die "pre-render did not finish"
  done_ simcache
fi

# ---- XLS-R weights into HF_HOME ------------------------------------------------
if want weights && ! skip weights; then
  say "$XLSR @ $XLSR_REV -> $HF_HOME"
  "$PY" -c "from transformers import Wav2Vec2Model as M; M.from_pretrained('$XLSR', revision='$XLSR_REV'); M.from_pretrained('$XLSR'); print('ok')"
  done_ weights
fi

# ---- verify: tests, MamBo on the GPU, a short training smoke run ---------------
if want verify; then
  say "verify"
  cd "$PROJECT"
  "$PY" harness/test_metric.py | tail -1
  "$PY" scripts/test_submission.py | tail -1
  "$PY" - <<'PY'
import sys, torch; sys.path.insert(0, "src")
from model import XLSRAasist
m = XLSRAasist(backend="mamba", mambo_variant="mambo3", condition_head=True, device="cuda")
x = torch.randn(2, 64600, device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    y, c = m(x, return_condition=True)
y.sum().backward()
print(f"  MamBo-3 model ok: {m.param_summary()}  out {tuple(y.shape)} cond {tuple(c.shape)}")
PY
  if [ "$SMOKE" = 1 ]; then
    echo "  60-step training smoke run (first one compiles Triton kernels: a few minutes)"
    PYTHONUNBUFFERED=1 "$PY" src/train.py --exp _setup_smoke --backend mamba --mambo-variant mambo3 \
      --condition-head --pcl-weight 0.3 --bucket-mix 0.35,0.15,0.35,0.15 --sim-prob 1.0 \
      --sim-cache "$ROOT/data/sim_cache" --gpu-rawboost --lr 8e-6 --head-lr 8e-4 \
      --batch-size 16 --max-steps 60 --val-every 50 --val-limit 200 --workers 8 --gpu-mem-gb 20 \
      2>&1 | grep -E "sim cache|repro|threshold search| step 50/|val step 50\] clean" || die "smoke run failed"
    rm -rf "$ROOT/exp/_setup_smoke"
  fi
  free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
  gpu_gb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  cap=$(( gpu_gb / 1024 - 4 ))
  cat <<EOF

=====================================================================
 Setup complete.  $free GB free on $ROOT.

 Run inside tmux, one preset per experiment (configs/*.env):
   cd $PROJECT
   WORKERS=$JOBS GPU_MEM=$cap CONFIG=configs/exp1.env ./run_exp1.sh   # 80.47
   WORKERS=$JOBS GPU_MEM=$cap CONFIG=configs/exp2.env ./run_exp1.sh   # 78.04
   bash scripts/prep_exp3.sh                                          # once, ~5 min
   WORKERS=$JOBS GPU_MEM=$cap CONFIG=configs/exp3.env ./run_exp1.sh   # dev split
   Exp-4/5/6: configs/exp4.env (XLS-R-1B), exp5.env (mHuBERT-147), exp6.env (all layers)

 Batch 128 needs ~61 GiB; on a GPU with less memory lower BATCH (and scale LR/HEAD_LR
 by the same factor -- 8e-6 / 8e-4 are tuned for 128).
=====================================================================
EOF
fi
