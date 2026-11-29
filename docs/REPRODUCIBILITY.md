# Reproducibility

Every run from Exp-1.7 onward records enough to be reconstructed exactly.

## What each experiment directory contains

```
/mnt/rtc-sdd/exp/<name>/
├── best.pt           weights + fitted threshold + embedded provenance
├── config.json       args, git commit, dirty flag, branch, command line,
│                     hostname, torch/CUDA versions, GPU model, start time
├── pip_freeze.txt    the exact environment
├── reproduce.sh      runnable re-creation of this experiment
└── tb/               TensorBoard scalars
```

`best.pt` carries its own provenance, so a checkpoint found on its own still says which
commit and command produced it.

## Seeding

All of these are fixed from `--seed`:

| source | how |
|---|---|
| Python `random`, `PYTHONHASHSEED` | seeded |
| NumPy | seeded |
| torch CPU + all CUDA devices | seeded |
| cuDNN | `deterministic=True`, `benchmark=False` |
| DataLoader shuffling / `WeightedRandomSampler` | explicit `torch.Generator` |
| per-item augmentation (RawBoost, RTC simulator) | `default_rng(seed * 1_000_003 + index)` |

The last one matters: augmentation RNG is derived from the **item index**, not from a
shared stream, so results do not depend on worker count or iteration order.

## Known limits — stated honestly

- **Since the sim cache (exp1_mambo3 onward), runs are not bitwise reproducible.** Which of
  the 4 pre-rendered variants a draw reads comes from per-worker OS entropy, on purpose:
  the per-index RNG above is identical every epoch, so it would pin each clip to one
  variant. The cache files themselves are deterministic (seeded per clip and variant), so a
  re-run sees the same set of variants in a different order -- statistically equivalent,
  not identical.

- **bf16 autocast is not bitwise deterministic** across GPU models. Same GPU and same seed
  reproduces; a different GPU may differ in the last digits.
- **A dirty git tree is flagged, not blocked.** `config.json` records `git_dirty`, and the
  run prints a warning. Treat any dirty-tree result as indicative, not reproducible.
- Runs before Exp-1.7 lack this metadata. Their configs are in `docs/EXP_LOG.md` but they
  are not exactly reconstructable, and should be re-run if a number needs to be defended.

## To reproduce a run

```bash
cat /mnt/rtc-sdd/exp/<name>/config.json          # check git_commit and git_dirty
git checkout <git_commit>
bash /mnt/rtc-sdd/exp/<name>/reproduce.sh
```

## Data

RTCFake is gated and immutable: `JunXueTech/RTCFake` at commit
`63b6818717579794896445247fc51ad364282e7e`. The simulated noisy dev set is regenerated
deterministically by `scripts/make_noisy_dev.py`, which seeds per item by index.

External augmentation corpora: ESC-50 (`master`) and MUSAN — **`noise/` and `music/` only;
`speech/` is banned by FAQ Q7 and `augment/acoustic.py` asserts it is never loaded.**

## A new VM, from nothing

`scripts/setup_vm.sh` rebuilds everything exp1_mambo3 and exp2_mambo3_ls01 needed, and
verifies it. Config sits at the top; every step is idempotent and re-runnable.

```bash
export HF_TOKEN=hf_...            # an account with RTCFake access approved
export GITHUB_TOKEN=ghp_...       # only if the repo is private and git has no other auth
tmux new -s setup
bash setup_vm.sh                  # ~1.5-2 h; STEPS="data noise" runs a subset
```

| step | what | from |
|---|---|---|
| conda, env | conda-forge python 3.10.22 + ffmpeg 9.0.2 (libopus), torch 2.5.1+cu121, then `env/requirements-sdd.lock` with `--no-deps` | exact pip freeze of the box that trained exp1/exp2 |
| code | real `git clone` (train.py then reads the commit from git; no `GIT_SHA` stamp needed) | `GIT_REF`, default `main` |
| data | `JunXueTech/RTCFake` @ `63b68187...`, three tarballs extracted under `data/wav/`; every protocol id checked on disk | Hugging Face (gated) |
| noise | ESC-50 `master`; MUSAN `noise/` + `music/` only -- `speech/` is never extracted | OpenSLR 17, GitHub |
| noisydev | `scripts/make_noisy_dev.py` | deterministic per item |
| simcache | `augment/prerender_sim.py --variants 4`, seed 1234 | deterministic per clip+variant |
| weights | `facebook/wav2vec2-xls-r-300m` @ `1a640f32...` into `$ROOT/hf` | Hugging Face |
| verify | both test suites, a MamBo-3 forward/backward, a 60-step training smoke run | |

`ROOT` must stay `/mnt/rtc-sdd`: `src/data.py`, `augment/*` and the ffmpeg path in
`augment/rtc_chain.py` hardcode it. The script prints the exact Exp-1 / Exp-2 commands at
the end, sized to the new GPU and core count. Exp-1 is reproduced with `THR_SEARCH=uniform`,
which is how it originally ran.
