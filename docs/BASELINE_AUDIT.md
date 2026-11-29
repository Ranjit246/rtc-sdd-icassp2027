# Baseline + Dataset Audit — 2026-10-03

Sources audited:
- `baseline/` — clone of https://github.com/JunXue-tech/RTC-SDD @ `bb68fcb` (7 commits, 264 KB, code only)
- https://huggingface.co/datasets/JunXueTech/RTCFake — **not downloaded, gated**
- https://www.junxue.tech/rtc-sdd-challenge/ — rules / instructions / FAQ scraped

---

## 1. Dataset: blocked on manual approval

`hf download` returns `Access denied. This repository requires approval.`
The repo is `gated: manual`; approval is granted only to teams that completed the official
challenge registration form, and the HF request fields must match that form exactly.
Per the FAQ, approval normally lands **within 24 h** of registration being confirmed.

**This is the critical path.** Nothing in weeks 1–2 of the plan can start without it.

File manifest (readable from the API without access):

| File | Size |
|---|---|
| `data/wav/train.tar.gz` | 13.66 GB |
| `data/wav/progress.tar.gz` | 5.57 GB |
| `data/wav/dev.tar.gz` | 2.66 GB |
| `data/train_label.txt`, `data/dev_label.txt`, `data/progress.txt` | small |
| `data/meta/train_offline_online_pairs.csv`, `data/meta/dev_offline_online_pairs.csv` | small |

No `eval.txt` / `eval.tar.gz` yet — final eval data releases **Nov 9**.

**Disk:** 21.9 GB compressed, ~45 GB needed with extraction. This machine has **32 GB free**.
Local extraction of the full set will not fit. Plan for the GPU box or external storage.

**Note the `*_offline_online_pairs.csv` files.** The plan does not mention them. They give an
explicit mapping from each pre-transmission utterance to its post-transmission versions —
i.e. supervised (offline, online) pairs of the *same* content. That enables consistency /
invariance losses directly, and is a cleaner signal for platform invariance than the
gradient-reversal head alone.

---

## 2. Rules — facts the plan gets right, and three it misses

Verified correct in PLAN.md: 30/70 weighting with λ=0.3, **fixed 0.5 threshold** (stated
explicitly in the FAQ), noisy data absent from train and dev, no external speech data,
no ensembles, MUSAN **non-speech only**, local RTC simulation allowed.

The FAQ explicitly blesses the plan's simulator design: *"participants may use open-source
WebRTC audio processing modules, such as AEC, NS, and AGC"*. And the dataset construction
order is confirmed — Step 2 noise simulation, then Step 3 RTC transmission — so the plan's
"noise first, then platform" ordering claim is right.

Missing from the plan:

1. **Weight averaging across runs of the same model is explicitly permitted.**
   FAQ: allowed as long as inference uses a single model. SWA / EMA / model soup is a legal,
   cheap robustness-and-calibration gain the plan currently rules out under "no ensembles".
2. **Resynthesising official bonafide into new spoof samples is forbidden.**
   No vocoder/VC-based spoof augmentation. Closes off an otherwise obvious augmentation route.
3. **The eval protocol discloses neither condition nor language.**
   One score file covers both subsets; the organisers split it. You cannot calibrate clean and
   noisy separately — **a single operating point must serve both**, weighted 30/70. This makes
   the plan's calibration section more constrained than it reads, not less important.

Also worth holding onto:
- **The eval set is online-only.** "Clean" means acoustically clean but *still RTC-transmitted*.
  There is no offline audio at eval. Offline train data is auxiliary, not in-domain.
- The dataset is **bilingual (en + zh)** per the HF tags, and language is not disclosed per utterance.
- `DF_Arena_1B_V_1` is named as ineligible. wav2vec2 / WavLM / XLS-R remain fine.
- Progress stage opened Sept 1; the leaderboard currently lists 0 registered teams.

---

## 3. Code audit

Two systems, `xlsr_aasist` and `xlsr_nes2net`. `utils/data_utils.py` and `utils/RawBoost.py`
are **byte-identical** between them; `main_train.py` / `main_eval.py` differ only in the model
import and backend hyperparameters. So there is one shared pipeline with two heads.

### 3.1 Model selection is misaligned with the metric — the single biggest flaw

`main_train.py` selects the checkpoint by **lowest dev cross-entropy loss**, on a dev set that
is clean-only, with no Macro-F1 anywhere and no 30/70 weighting.

`grep` for `f1_score|macro|roc_curve|eer|threshold` across the whole repo returns **nothing**.
The repo cannot compute its own reported metric. The plan's "build the harness first" instinct
is not caution — it is a hard prerequisite.

### 3.2 The class weighting likely fights the fixed 0.5 threshold

```python
criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor([0.1, 0.9]).to(device))
```

Class 0 is spoof, class 1 is bonafide, and the submitted score is `probs[:, 0]` = P(spoof).
Weighting bonafide 9x biases the model *away* from predicting spoof, suppressing P(spoof) —
and the metric reads that probability at a hard 0.5. This is inherited verbatim from the
ASVspoof2019 LA recipe, where the ~1:9 bonafide:spoof ratio justifies it. Whether RTCFake has
that ratio is unknown until the labels download.

**First thing to check on download: the actual train/dev class balance.** If it is anywhere
near balanced, this weighting is both unjustified and actively costly at a fixed threshold,
and is a plausible contributor to the baseline's weak noisy Macro-F1 (64.4 vs 91.5 clean).

### 3.3 Input length is fixed at 4.03 s by the loader — but not by the model

`pad_audio` crops to 64600 samples (4.03 s) at both train and eval time.

> **Correction (2026-10-11).** An earlier version of this audit claimed AASIST hard-codes the
> input length via `self.pos_S = nn.Parameter(torch.randn(1, 42, 64))`. That is wrong. The 42
> is `128 // 3` — the *feature* axis from `self.LL = nn.Linear(1024, 128)` after
> `max_pool2d(3, 3)` — not a time axis. The temporal axis is collapsed by attention
> (`m = torch.sum(x * w1, dim=-1)`) *before* `pos_S` is added, and `e_T` carries no positional
> embedding at all. Verified by running the backend at 2 s, 4 s and 8 s: all produce valid
> logits. **Both backends accept variable-length input; the 4.03 s crop is purely the
> loader's choice and is free to change.**

Two consequences:
- **No random cropping during training.** Every epoch sees the same first 4.03 s of each file.
  Free augmentation diversity is being left on the table.
- **At eval only the first 4.03 s is scored**, with no chunking or score averaging over the
  utterance. Easy win available here.

### 3.4 Full fine-tune of XLS-R at lr 1e-6, no scheduler, no freezing

Nothing calls `requires_grad_(False)`; all ~316 M parameters train, with a constant Adam
lr of 1e-6, no warmup and no scheduler. `--batch_size 32` in `run_train.sh`.

Memory: params + grads + Adam moments alone is ~5 GB before activations. Batch 32 over 4 s of
wav2vec2 activations will very likely **OOM on a 24 GB 4090**. The plan's $35–70 budget assumes
a 4090; expect to drop to batch 8–16 with gradient accumulation, which changes the GPU-hour
estimate. Budget accordingly or plan for LoRA / partial fine-tune as the plan already allows.

Disk: a checkpoint is a full fp32 state_dict, ~1.26 GB, and `main_train.py` writes a new
`epoch_N_dev_loss_X.pth` on *every* improvement in addition to `best_model.pth`. Over 100
epochs this will fill a disk. Add pruning or keep best-only.

### 3.5 Latent eval-mode bug in the SSL wrapper

```python
def extract_feat(self, input_data):
    if next(self.model.parameters()).device != input_data.device \
       or next(self.model.parameters()).dtype != input_data.dtype:
        self.model.to(input_data.device, dtype=input_data.dtype)
        self.model.train()        # <-- unconditional, overrides model.eval()
```

In the standard path this does not fire — `main_eval.py` moves the model to the device before
the first batch, so device and dtype already match. But any mixed-precision or device-placement
change will trip it, silently putting the XLS-R encoder into train mode during scoring
(dropout and LayerDrop active), producing **non-deterministic eval scores**. Worth deleting
before touching AMP.

### 3.6 Environment will not install as pinned

- `torch==2.5.1+cu121` / `torchaudio==2.5.1+cu121` / `torchvision==0.20.1+cu121` are **not on
  PyPI** — `requirements.txt` has no `--extra-index-url https://download.pytorch.org/whl/cu121`.
  A plain `pip install -r requirements.txt` fails.
- `fairseq` is pinned to a git SHA (`a54021305`) with `omegaconf==2.0.6` / `hydra-core==1.0.7`.
  This is the usual fairseq build pain; install `cython` and `numpy==1.26.4` *before* fairseq
  or the build fails. Python 3.10 is required, as the README says.
- The README's `pip -r requirements.txt` is missing `install`.
- `cp_path = '/path/to/pretrained/xlsr2_300m.pt'` is **hard-coded in both model files** and must
  be edited by hand; the checkpoint (~1.2 GB) is a separate fairseq download.
- `run_train.sh` reads protocols from `./dataset/` while `DATA_ROOT` points at `.../wav` —
  the README puts the label files at the data root. Symlink or fix the paths.

### 3.7 Smaller things

- `read_protocol` keys labels by utterance id in a dict; duplicate ids silently overwrite.
- It also accepts the 5-column ASVspoof format (`parts[1]`, `parts[4]`), unused here.
- `--algo` defaults to 5 (LnL convolutive + ISD additive) and `run_train.sh` does not override
  it, so RawBoost **is** on in training and correctly off for dev/eval.
- The score file is written as `relative/path.wav score`, while Codabench wants `id score`.
  Confirm on download that the protocol id *is* the relative path.

---

## 4. Answers to the plan's two open questions

**(a) Are platform and generator labels in the training metadata?**
From the baseline README and loader: the protocols are **two columns only** — path and
`spoof`/`bonafide`. No platform column, no generator column. `read_protocol` parses nothing else.

So the gradient-reversal head and grouped CV depend on recovering those labels from the
**directory structure / filename convention** under `wav/train/{offline,online}/...`, or from
`data/meta/*_offline_online_pairs.csv`. Both are unverifiable until download. **Treat this as
an open risk against the plan's domain-adversarial component** — if platform is not recoverable,
the gradient-reversal head (Q3 of the paper) has no labels to reverse on, and the paired
offline/online CSVs become the fallback mechanism for platform invariance.

**(b) Split sizes?** Not determinable without access. Compressed sizes 13.66 / 2.66 / 5.57 GB
for train / dev / progress, and the HF tag is `size_categories:10K<n<100K`.

---

## 5. What to do next, in order

1. **Submit the challenge registration form, then the HF access request with matching details.**
   Everything else is downstream of this. ~24 h turnaround.
2. While waiting, build the harness — it needs no data: exact Macro-F1 at fixed 0.5, the 30/70
   weighting, and ECE. Verify it reproduces the README's numbers once scores exist.
3. On download, immediately check: train/dev **class balance**, whether **platform and generator
   are recoverable from paths**, the contents of the **pairs CSVs**, and whether protocol ids
   match the required submission ids.
4. Revisit `CrossEntropyLoss(weight=[0.1, 0.9])` against the measured balance before any training run.
5. Fix the environment pins and the hard-coded `cp_path` before the first GPU hour is spent.
6. Add to the plan: SWA/weight-averaging (legal), random cropping, and multi-chunk eval scoring.
