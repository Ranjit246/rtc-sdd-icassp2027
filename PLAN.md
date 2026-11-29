# RTC-SDD Challenge — Plan

**Real-Time Communication Speech Deepfake Detection**, ICASSP 2027.
Detect AI-generated speech **after it has passed through real communication platforms**
(Zoom, WeChat, QQ, DingTalk, Lark, VooV, Telegram).

- Challenge: https://www.junxue.tech/rtc-sdd-challenge/
- Baseline: https://github.com/JunXue-tech/RTC-SDD
- Platform: Codabench · Data: RTCFake (HuggingFace, after registration ~24 h)
- **Complete rules / FAQs / format: [docs/RULES.md](docs/RULES.md)** — the canonical reference
- **Architecture survey + recommendation: [docs/ARCHITECTURE_SURVEY.md](docs/ARCHITECTURE_SURVEY.md)** (2026-10-11)
- Baseline + dataset audit: [docs/BASELINE_AUDIT.md](docs/BASELINE_AUDIT.md) (2026-10-03)

---

## Task

Output **one spoof-likelihood score in [0,1] per utterance**. Submission is a
two-column file: `utterance_id score`.

**Metric:** Macro-F1 (mean of spoof-F1 and bonafide-F1) at a **fixed 0.5 threshold**,
final score weighted **30 % clean + 70 % noisy**.

**Dataset (RTCFake):** 10 speech generation methods (TTS/VC) × 7 real RTC platforms,
plus environmental noise (echo, keyboard, footsteps, rain, office, coffee shop).

**Evaluation generalizes to unseen speakers, unseen generators, and unseen platforms.**

**The eval set is online-only.** It contains *no* offline audio — "clean" means acoustically
clean but **still RTC-transmitted**. The offline half of the training data is auxiliary,
not in-domain. The data is also **bilingual (en + zh)**, undisclosed per utterance.

---

## Data discipline — strict, non-negotiable

The official workflow. Every experiment follows it; no exceptions, no "just to look".

> **3. Train and validate your system.** Train on the official training data, tune on the
> development set, and report validation performance. **Avoid using progress or final
> evaluation data for tuning or analysis.**

Rule 2 states it as a prohibition: progress and final evaluation sets must not be used for
**training, parameter tuning, model selection, pseudo-labeling, manual annotation, or manual
analysis**.

| | Allowed | Forbidden |
|---|---|---|
| **train** | training, augmentation source | — |
| **dev** | tuning, model selection, calibration fitting, reporting | — |
| **progress** | submit scores; read back the leaderboard number | tuning, selection, calibration, inspecting audio or IDs |
| **eval** | submit scores | everything else |

What this rules out in practice — each of these is tempting and each is a violation:

- Choosing a threshold, temperature or checkpoint because it scored better on the progress leaderboard.
- Branching on anything read out of an evaluation utterance ID — including the `clean/` vs
  `noisy/` and `zh/` vs `en/` path components the Codabench examples show.
- Pseudo-labelling progress or eval audio, or pretraining on it unlabelled.
- Listening to evaluation audio, or computing statistics over it, to decide what to build.
- Fitting score normalisation (mean/std, rank transform) over the evaluation score file.

**The fitness function is `harness/`, never the leaderboard.** Model selection and calibration
are decided on the dev split and our simulated-noisy dev set. The progress leaderboard is a
*sanity check on a number we already predicted* — if our harness says 96 and progress says 79,
that is information about our harness, not a cue to tune. Budget: 120 progress submissions,
but each one used as a tuning signal is a rule violation, so a handful of confirmation
submissions is the correct usage, not 120 shots.

This is also why the final-phase shake-up is likely to favour a disciplined entry: 10
submissions on a fresh set punishes anyone whose recipe was fitted to the progress leaderboard.

---

## Submission format

Two-column text file named exactly `scores.txt`, scores normalised to `[0, 1]`, higher = more
likely spoofed:

```text
clean/online/zh/Progress_000000.wav 0.0123
noisy/online/zh/Progress_000003.wav 0.9871
clean/online/en/Progress_000004.wav 0.4410
```

- Every utterance ID in the official list appears **exactly once** — none omitted, none added.
- The ID is the protocol path verbatim; do not rewrite or normalise it.
- Zipped with `scores.txt` **at the root** of the archive:

```text
submission.zip
└── scores.txt
```

- Upload to the matching Codabench phase. **Limits: progress 5/day, 120 total · final 2/day,
  10 total.** Leaderboard rule is `Force_Best` on weighted Macro-F1.

`scripts/` owns this packaging, and it validates ID coverage against the protocol before
zipping — a malformed or incomplete file burns one of a scarce number of submissions.

---

## The three facts that define the strategy

**1. The 70 %-weighted noisy subset has NO training data.**
Noisy speech is reserved for evaluation — it is in neither train nor dev. So 70 % of the
score depends on a condition reachable *only* through augmentation we build ourselves.
Augmentation is not a tweak here; it is the core of the task.

**2. Triple unseen axis** — speakers, generators, platforms. The grouped-CV-by-group
methodology from VoiceMOS maps directly onto this.

**3. Fixed-threshold metric under distribution shift.**
A model calibrated on clean dev will be systematically miscalibrated on noisy eval.
This is the dominant failure mode, and the biggest opportunity: most teams optimise
EER (threshold-free) and will be punished by the fixed 0.5 operating point.

**And the operating point is shared.** One score file covers both subsets and the organisers
split it. The Codabench instructions show utterance IDs that *do* encode condition and language
(`clean/online/zh/...`, `noisy/online/en/...`), while the FAQ states neither is disclosed —
but this is moot: **reading condition off the eval ID to choose a threshold is analysis of the
evaluation set, which Rule 2 forbids.** See *Data discipline*. So a **single** operating point
serves both, weighted 30/70 — unless the *model itself* infers the condition from audio
(see *Calibration protocol*).

---

## Rules (constrain the design)

- ❌ No external **speech** datasets for training
- ✅ Public pretrained weights allowed **if not pretrained on spoofing data**
  (wav2vec2 / WavLM / XLS-R all qualify)
- ✅ Augmentation with **non-speech** datasets and **simulated RTC processing** allowed
- ❌ **Single model only — no ensembles.** No combining predictions, scores or outputs
  from independently trained models.
- ✅ **Weight averaging across runs of the same model IS permitted** (FAQ), as long as
  inference uses one model. SWA / EMA / model soup is a legal, cheap gain — take it.
- ❌ **No resynthesising official bonafide into spoof.** Vocoder- or VC-based generation of
  extra spoof samples from official data is forbidden; that augmentation route is closed.
- ❌ Official data must not be **transmitted through real RTC platforms**. Local, offline
  simulation is explicitly allowed — the FAQ names WebRTC **AEC / NS / AGC** modules.
- ❌ MUSAN **speech** subset banned (non-speech portion is fine). `DF_Arena_1B_V_1` named
  as ineligible; wav2vec2 / WavLM / XLS-R remain fine.

---

## Architecture

| Component | Choice |
|---|---|
| Frontend | wav2vec2-**XLS-R-300M**, partial fine-tune or LoRA |
| Back-end | **AASIST** (graph attention) |
| Loss | Class-balanced BCE **+ optional gradient reversal on platform ID** |
| Output | Single **calibrated** probability |

The domain-adversarial head (gradient reversal on platform label) pushes the encoder
toward **platform-invariant** spoofing cues — directly targeting the unseen-platform
axis, and a clean testable claim for the paper.

> ⚠️ **Open risk: the platform labels may not exist.** The official protocols are **two
> columns only** — path and `spoof`/`bonafide`. No platform column, no generator column.
> Recovering them depends on the directory/filename convention under
> `wav/train/{offline,online}/...`, unverifiable until the data downloads. If platform IDs
> are not recoverable, the gradient-reversal head has nothing to reverse on and **Q3 of the
> paper loses its mechanism**.
>
> **Fallback — and possibly the better primary:** `data/meta/{train,dev}_offline_online_pairs.csv`
> map each pre-transmission utterance to its transmitted versions, giving supervised
> **same-content (offline, online) pairs**. A consistency / invariance loss over those pairs
> targets platform invariance *directly*, needs no platform labels, and is a cleaner claim
> than adversarial training. Inspect these CSVs first.

---

## Augmentation pipeline — the main lever

The evaluation noise types are *named*, so build a matched simulator from allowed
non-speech corpora (FSD50K, WHAM!, DEMAND, MUSAN non-speech portion).

**Order matters and most teams will get it wrong.** Noise is captured acoustically
first; the platform then processes the already-noisy signal. **Confirmed** by the official
dataset-construction description: Step 2 noise simulation, *then* Step 3 RTC transmission.

```
clean speech
  → ACOUSTIC LAYER
      RIR convolution (echo / reverb)
      additive noise: keyboard, footsteps, rain, office, coffee shop
  → RTC PLATFORM CHAIN
      noise suppression (RNNoise / DeepFilterNet)
      AGC / dynamic range compression
      codec: Opus / SILK at real platform bitrates
      packet loss + concealment, jitter
  → RawBoost (standard anti-spoofing augmentation)
```

The **noise-suppression stage is critical**: platforms denoise aggressively, which
strips exactly the high-frequency artifacts that betray synthesis. Train through it or
the noisy subset (70 % of the score) will collapse.

---

## Validation harness — build FIRST, before any modelling

Four components:

1. Hold out **whole platforms** → unseen-platform generalization
2. Hold out **whole generators** → unseen-generator generalization
3. Hold out **speakers** → unseen-speaker generalization
4. A **simulated-noisy dev set** (no real one exists)

Score with the **exact challenge metric**: Macro-F1 @ fixed 0.5, weighted 30/70.
Measure the real objective from day one.

**This is a hard prerequisite, not caution.** The baseline repo contains *no* metric code at
all — grepping it for `f1_score|macro|eer|threshold` returns nothing, so it cannot compute
the numbers in its own README. It also selects checkpoints by **clean dev cross-entropy**,
which is the single biggest flaw in the baseline and exactly the misalignment this harness
exists to remove.

> Lesson carried from VoiceMOS: a validation harness calibrated to the real
> objective is what makes every later decision trustworthy.

---

## Calibration protocol

- Fit **temperature scaling** on a dev split *augmented to resemble the noisy eval* —
  never on clean dev
- Weight the calibration set 30/70 to match scoring
- Validate calibration on **held-out platforms**, not seen ones
- Track **ECE** alongside Macro-F1 so drift is visible, not just accuracy

**The 0.5 threshold is not a real constraint.** The metric reads the score at 0.5, but we
choose what our scores mean: any monotone remap is part of the model's output mapping. If the
optimal operating point on the simulated-noisy dev is 0.37, ship `remap(0.37) = 0.5`. The
threshold is free; **choosing it correctly under shift is the whole problem.** Two consequences:

- The Macro-F1-optimal threshold is *not* the accuracy-optimal one — it sits near where the
  two per-class F1s balance, and it moves with the eval class ratio.
- Because the subsets are scored separately then combined 30/70, a shared threshold must be
  optimised against the **weighted** objective, which pulls it most of the way toward the
  noisy-optimal point, not the midpoint.

**Condition-aware calibration — the compliant form.** A per-condition operating point is worth
real points at this accuracy, but it must come from the model, not from the protocol:

- ❌ **Do not** read `clean/` vs `noisy/` out of the evaluation utterance ID and branch on it.
  That is parameter tuning conditioned on evaluation data — a Rule 2 violation.
- ✅ **Do** add a second head to the same network that predicts the noise condition *from the
  audio*, and remap the spoof score by the predicted condition. One network, two heads, trained
  on our own augmented data — a legal single model, and the inference uses no protocol metadata.

---

## Timeline (Oct 3 → Nov 16, 2026)

| Week | Deliverable |
|---|---|
| 1 | Register + Codabench; reproduce baseline; **build harness + simulated-noisy dev + exact metric fn** |
| 2 | XLS-R + AASIST working; clean-condition performance established |
| 3 | **Augmentation pipeline** — acoustic layer + RTC chain + RawBoost |
| 4 | **Calibration** for fixed threshold; domain-adversarial platform invariance; ablate |
| 5 | Freeze recipe; run paper ablations; submit to progress leaderboard |
| 6 | Final eval opens **Nov 9** → submit by **Nov 16** |

**Key dates:** final eval begins Nov 9 · submission **Nov 16** · results Nov 23 ·
invited 2-page paper **Jan 7, 2027** · camera-ready Jan 28 ·
full-length versions invited to **IEEE Open Journal of Signal Processing**.

---

## The paper — instrument from day one, do not retrofit

- **Q1 (primary): Does simulated RTC processing transfer to real platform transmission?**
  Ablate each simulator stage (codec / packet loss / NS / AGC) against real-platform
  eval performance. The rules permit simulation; evaluation uses real transmission —
  so this is both the winning strategy and a genuine research question.
- **Q2: Calibration under distribution shift.** Does a clean-calibrated model stay
  calibrated on noisy and unseen platforms? Report ECE + Macro-F1 together.
- **Q3: Does platform-invariant training help unseen platforms?** The gradient-reversal
  ablation.

Q1 + Q2 make a coherent 2-page paper and a solid OJSP extension.

---

## Budget

XLS-R-300M fine-tuning ≈ 10–20 GPU-hours per run; 6–8 runs ≈ **$35–70** on a rented
4090. Offload development to Kaggle's free GPU hours to stretch it further.
Comfortably inside $100.

**Caveat from the audit.** The baseline full-fine-tunes all ~316 M params at `batch_size 32`
with no freezing; params + grads + Adam moments alone is ~5 GB before activations, so batch 32
will likely **OOM on a 24 GB 4090**. Expect batch 8–16 with gradient accumulation, which raises
the GPU-hour estimate — or go to LoRA / partial fine-tune, which this plan already allows.

**Disk.** 21.9 GB compressed (train 13.66 / progress 5.57 / dev 2.66), ~45 GB extracted.
This laptop has ~32 GB free — the full set does not fit locally. Stage it on the GPU box.
Baseline checkpoints are ~1.26 GB each and it saves one per dev-loss improvement; keep best-only.

---

## Immediate actions

- [ ] **Submit the team registration form**, then the HF access request with *exactly*
      matching details. **This is the critical path** — RTCFake is `gated: manual` and
      `hf download` currently returns `Access denied. This repository requires approval.`
      Approval is ~24 h after registration is confirmed. Nothing in weeks 1–2 starts without it.
- [ ] Apply to the competition on Codabench
- [x] ~~Clone the baseline repo~~ → `baseline/` @ `bb68fcb`; audited in [docs/BASELINE_AUDIT.md](docs/BASELINE_AUDIT.md)
  - **(a) Platform/generator labels — ANSWERED 2026-10-11: they do not exist.** Paths are
    `{offline|online}/{en|zh}/Split_NNNNNN.wav`; no platform, no generator, anywhere.
    **The gradient-reversal head has no labels** — PCL paired consistency is the route to
    platform invariance instead. See [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md).
  - **(b) Split sizes — ANSWERED:** train 75,785 · dev 15,204 · progress 30,279 utterances.
    Class balance **1 bonafide : 4.28 spoof**.
- [x] ~~Download RTCFake once access is approved~~ → protocols + manifests in `data/rtcfake/`
      (2026-10-11). Audio tarballs deliberately **not** pulled locally — ~45 GB extracted vs
      ~32 GB free; they go straight to the GPU box.
- [ ] **Build the harness while waiting** — it needs no data: exact Macro-F1 @ 0.5, the 30/70
      weighting, ECE. Validate it against the baseline's published numbers once scores exist.
- [ ] Fix the environment before spending a GPU hour: `requirements.txt` pins
      `torch==2.5.1+cu121` with **no `--extra-index-url`**, so `pip install -r` fails outright;
      `cp_path` to `xlsr2_300m.pt` is **hard-coded in both model files**; fairseq is pinned to a
      git SHA and needs `cython` + `numpy==1.26.4` installed *first*. Python 3.10.

### Verify the moment the data lands

1. ~~Class balance~~ → **1 : 4.28**. The baseline's `[0.1, 0.9]` is a 1:9 correction, so it
   **over-corrects ~2×** — directionally right, not backwards. Inverse-frequency is `[0.19, 0.81]`;
   sweep it on degraded dev rather than assuming a value.
2. ~~Platform/generator in paths~~ → **absent**. Adversarial head is unrunnable on platform ID.
3. ~~Pairs CSV~~ → 38,660 train rows, **37,125 with a real partner, 1,535 unpaired** (empty
   `online_id`) which the consistency term must skip.
4. ~~Protocol ids vs submission ids~~ → they match; the path *is* the id.
5. **⚠️ New:** progress IDs encode `clean|noisy` and `zh|en`; eval IDs reportedly will not.
   **Parse nothing from the path** — a correctness requirement now, not only a rules one.
6. **⚠️ New:** noisy is only **19.2 % of the progress set (5,826 utts) but carries 70 % of the
   score.** Weight every decision accordingly.

### Free wins the baseline leaves on the table

- **Random cropping during training.** `pad_audio` always takes the first 64600 samples, so
  every epoch sees the identical 4.03 s of each file.
- **Multi-chunk eval scoring.** Only the first 4.03 s is scored, with no averaging over the
  utterance.
- **SWA / weight averaging** — explicitly legal (see *Rules*).
- Longer crops are available in **both** backends. (An earlier note here claimed AASIST was
  locked to 64600 samples by `pos_S`; that was wrong — its 42 is `128//3` on the *feature*
  axis, and the time axis is attention-pooled before `pos_S` is applied. Verified at 2/4/8 s.)
- ⚠️ Delete the unconditional `self.model.train()` inside `SSLModel.extract_feat` before
  touching AMP or device placement — if it fires during scoring it puts XLS-R in train mode
  (dropout + LayerDrop active) and makes eval scores **non-deterministic**.

---

## Layout

```
baseline/    official baseline clone (XLS-R+AASIST, XLS-R+Nes2Net) — reference only
data/        RTCFake + manifests (gitignored)
src/         model, training, inference
harness/     grouped splits, simulated-noisy dev, exact metric
augment/     acoustic layer + RTC chain + RawBoost
configs/     experiment configs
scripts/     data prep, submission packaging
results/     scores, ablations, figures
docs/        paper draft, notes
```
