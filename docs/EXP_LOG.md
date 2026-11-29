# Experiment log

## Exp-1.0 — baseline reproduction — ❌ FAILED THE GATE

**Target:** ~72.5 weighted Macro-F1. **Got:** 0.157. Run completed 5 epochs / 11,800 steps.

| | |
|---|---|
| config | XLS-R-300M (HF), last layer, full fine-tune, 4.03 s crop, RawBoost algo 5, lr 1e-6, batch 32 |
| final | clean 0.163 · noisy 0.154 · **weighted 0.157** |
| at best threshold | **~0.50 throughout, never improved** |

The second row is the diagnostic one. Macro-F1 of 0.50 at the *optimal* threshold is chance
level, so this was never a calibration problem — the model learned nothing.

### Bug 1 — inverted class weights (found during the run, fixed, re-run)

The baseline maps `spoof→0, bonafide→1` and passes `[0.1, 0.9]`, upweighting **bonafide**
(the minority class) 9×. Our mapping is `bonafide→0, spoof→1`, so the identical string
upweighted **spoof** instead. The model collapsed to predicting spoof for everything.

Caught because the metric froze at exactly 0.4503 — the "all spoof" value — while ECE
degraded. The *loss* looked entirely plausible throughout. **This is the argument for
validating on the real metric from step one rather than on loss.**

### Bug 2 — missing input normalisation (found by the overfit check)

XLS-R was pretrained on zero-mean unit-variance waveforms (`do_normalize: True`;
`normalize: true` in fairseq). fairseq applies this internally — HF's `Wav2Vec2Model` does
not, because it belongs to the feature extractor we bypass. We were feeding raw audio at
**std ≈ 0.079, about 13× too small**. Fixed in `_SSLAdapter.extract_feat`.

### The diagnostic that mattered

After the full run failed, the right move was not to tune hyperparameters but to ask
**can the model memorise 128 examples?** It could not, at any learning rate, and loss
*increased*. That rules out optimisation and points at a structural fault.

Isolating further:

| test | result |
|---|---|
| frontend features, linear probe on frozen mean-pooled features | **100 % train accuracy** |
| AASIST backend, frozen frontend, lr 1e-4 | 57.8 % after 10 epochs |
| backend gradient norm | 1.17e+02 — large, flowing, likely diverging |

**So XLS-R features are good and separable; the fault is in the AASIST path.** Bug 2 was real
and worth fixing, but it was not the whole story.

### Still open
- Why AASIST will not fit a tiny set when the same code reaches 72.5 upstream.
- Suspects: optimiser settings for the backend (the sweep in progress), heavy internal
  dropout (0.5 / 0.3 / 0.2) against 128 examples, or a feature-scale mismatch between
  fairseq's `features_only` output and HF's `hidden_states[-1]`.

### Carried forward
- **Never judge a run by loss alone.** Both bugs produced plausible loss curves.
- **Run the overfit check before any long run.** It cost minutes and would have saved the
  ~90-minute training run that failed.
- The gate did its job: it caught two real bugs before they contaminated Exp-1.1 onward.

---

## Exp-1.0b / 1.0c — both collapsed to a constant

After fixing input normalisation and adding parameter groups, two further runs failed, and
the failure mode is worth recording precisely because the loss curves looked fine in both.

**Computed directly from the dev set** (1,500 items, 81.7 % spoof):

| degenerate prediction | clean | noisy | FINAL |
|---|---:|---:|---:|
| all bonafide | 0.1592 | 0.1506 | **0.1532** |
| all spoof | 0.4477 | 0.4514 | **0.4503** |

Those constants match the observed scores to four decimal places:

| run | class weight | what it did | score |
|---|---|---|---:|
| 1.0 | `0.1,0.9` spoof-heavy | predicted all spoof | 0.4503 |
| 1.0b | `0.9,0.1` bonafide-heavy | predicted all bonafide | 0.1532 |

**Neither run learned anything.** Both found the constant that minimised their weighted loss.

### Class weighting is the wrong tool here

On a 1 : 4.28 split, either extreme collapses the model. The baseline's weighting works for
the baseline because it trains ~20× longer at a uniform low lr; with a usable head lr the
model finds the degenerate solution first. Switched to **uniform weights**, and the operating
point is handled by calibration instead.

This is a concrete motivating example for contribution #2: class weighting is a crude,
fragile way to move the decision boundary, whereas a monotone remap moves it exactly, cannot
change ranking, and is fitted on the degraded dev set.

## Exp-1.0d — checkpoint selection was also wrong

With uniform weights, ECE fell from 0.46 to **0.0267** — the model began producing genuinely
calibrated probabilities. But the dev set is 82 % spoof, so a *correctly* calibrated model
assigns >0.5 to almost everything, and fixed-0.5 Macro-F1 collapses to the all-spoof constant
regardless of the ranking underneath.

**The training loop was selecting checkpoints on exactly that number**, so it would have kept
degenerate checkpoints and discarded good ones. Now selects on `final_at_best_threshold`,
which measures discrimination independently of the cut-off, and stores the fitted threshold
with the weights. Realising it at inference is legitimate: a monotone remap cannot change
ranking, and fitting a threshold on dev to apply at evaluation is ordinary calibration.

Noted against ourselves: `remap_to_half` was written into `harness/metric.py` as the paper's
central idea hours before a training loop was written that ignored it.

### Changes made since the original failure, and the evidence for each

| change | evidence |
|---|---|
| input normalisation | XLS-R requires unit variance; we fed std 0.079 |
| parameter groups (head lr 1e-4) | head reaches 93 % on the overfit set at 1e-3, 60 % at 1e-5 |
| uniform class weights | both extremes reproduce exact constant-prediction scores |
| select on remapped score | ECE 0.027 shows ranking exists that fixed-0.5 cannot see |

**Caveat: these were changed together.** Each was diagnosed before being changed, but none has
been isolated, so a clean attribution would need a small ablation before any of it is written up.

---

## Exp-1.0f — balanced sampling: the model finally learns

| step | clean | noisy | FINAL @0.5 | remapped | train acc (50/50 batches) |
|---|---:|---:|---:|---:|---:|
| 400 | 0.5357 | 0.5267 | **0.5294** | 0.5503 | 50.0 % |
| 800 | 0.6191 | 0.5040 | **0.5385** | 0.5770 | 51.4 % |

**First run to beat the all-spoof floor of 0.4503.** Train accuracy above 50 % on balanced
batches confirms genuine discrimination rather than a metric artefact.

### The lesson

The data is 82 % spoof, and **every loss-side fix merely changed which constant the model
collapsed to**:

| approach | outcome |
|---|---|
| bonafide-heavy weights | predicts all bonafide (0.1532) |
| spoof-heavy weights | predicts all spoof (0.4503) |
| uniform weights | predicts all spoof (train acc 80.3 % = the majority rate) |
| **balanced sampling** | **learns** |

The loss was never the lever. What the model *sees* was. Reweighting a loss cannot remove the
incentive to predict a constant when one class is 82 % of every batch; resampling does.

Also visible already: clean 0.6191 vs noisy 0.5040. The challenge's central difficulty —
degraded audio being much harder — reproduces in our own run.

## fairseq reproduction — abandoned after three attempts

Goal was a byte-exact baseline reproduction to remove the HF/fairseq ambiguity. Blocked by
dependency resolution: `omegaconf==2.0.6` (pinned transitively by the fairseq SHA the baseline
uses) has no installable distribution on Python 3.10 **or** 3.9 — it is listed on PyPI but
appears yanked.

**Decision: stop.** The HF path now trains, and three failed installs is enough evidence that
the cost is unbounded. The 3.8 GB `xlsr2_300m.pt` checkpoint is kept in `ckpt/` in case this
is revisited.

**Consequence to carry:** we have no independent reference number. Every result is relative to
our own pipeline, and the six bugs found today all lived in the gap between that pipeline and
the baseline's. Where a claim depends on matching the baseline, say so explicitly.

---

## fairseq reproduction — installed, and it clears our frontend

Earlier abandoned after three failed installs. The blocker was **our own pin**: the baseline's
`requirements.txt` specifies `omegaconf==2.0.6`, which appears yanked from PyPI, but fairseq
itself only needs `omegaconf<2.1` and **2.0.5 installs fine**. Three "fairseq is broken"
conclusions were one unexamined copied constant.

Remaining fix: the 2021 SHA uses `np.float`, removed in NumPy 1.24. Three `sed` substitutions.

```
FAIRSEQ_OK 1.0.0a0+a540213  torch 2.5.1+cu121
```

### The frontends are identical

Same waveform through fairseq's `model(x, mask=False, features_only=True)["x"]` and our HF
`hidden_states[-1]`:

| input | per-frame cosine | max abs diff |
|---|---:|---:|
| raw audio | **1.000000** | 6.68e-06 |
| normalised audio | **1.000000** | 4.59e-06 |

Float32 rounding. **Our HF reimplementation is numerically exact**, so none of the six bugs
came from the frontend port itself.

### ❗ Correction: input normalisation was a DEVIATION, not a bug fix

Recorded earlier as "Bug 2". That was wrong, and the error came from comparing
fairseq-on-raw against HF-on-normalised — an apples-to-oranges test that made a 0.935 cosine
look like a port error.

The facts, now verified:

- **The baseline normalises nowhere** — `grep` finds only `normalize_label`, which is about
  class labels.
- Normalising changes the features substantially: cosine 0.935 between raw and normalised —
  **identically in both frameworks**, confirming it is a real input difference, not a port bug.
- XLS-R's own feature extractor sets `do_normalize: True`, so normalising is defensible on its
  own terms and arguably the baseline's omission.
- **Its effect on accuracy has never been isolated.** The overfit check still failed after
  adding it; what actually unblocked training was balanced sampling, plus the learning rates.

So the bug count for today is **five, not six**, and one change currently in the recipe is an
untested deviation from the reference. Flagged so it is ablated before anything is written up.

### What fairseq is now good for

The reference path exists. The remaining use is to run `baseline/xlsr_aasist/main_train.py`
unmodified and obtain an independent ~72.5, which would give every later change something
real to be measured against.

---

## 🎯 First real submission — Codabench #977270, 2026-10-11

Exp-1.1 step 2400, remap threshold 0.882 applied.

| | Clean | Noisy | **Weighted** |
|---|---:|---:|---:|
| Official baseline | 91.47 | 64.36 | **72.50** |
| **Ours** | 78.72 | **67.18** | **70.64** |
| delta | −12.75 | **+2.82** | −1.86 |

### 1. We beat the baseline on the noisy subset

**67.18 vs 64.36** on the 70 %-weighted half — the half the simulator exists for. Measured on
real transmitted audio, not on our own dev set.

Clean/noisy gap: **ours 11.5, baseline 27.1**. Less than half. Training on simulated
transmission closed the gap on real data, reproducing what we saw on dev.

**This is the first evidence that the simulator's statistical fidelity translates into a
modelling gain on real evaluation data.** That link was the untested assumption under
contribution #1.

### 2. The dev harness predicted the real score to within 1 point

| | value |
|---|---:|
| dev remapped | 0.7164 → **71.64** |
| real progress | **70.64** |

The *remapped* number was the accurate predictor. Dev **FINAL @ 0.5 was 0.6085**, which would
have under-predicted by ten points.

So fitting a threshold on degraded dev and applying it to real evaluation data **works** —
the mechanism contribution #2 rests on, now demonstrated rather than argued.

### 3. Clean is where we lose, and it is recoverable

Decomposing the weighted score:

- baseline gains **3.82** on clean (0.3 × 91.47 vs 0.3 × 78.72)
- we gain **1.97** on noisy (0.7 × 67.18 vs 0.7 × 64.36)
- net: baseline ahead by 1.85

**Keep our noisy, match their clean → ~74.5, above the baseline.**

### 4. Direct evidence for self-conditioned calibration

83.4 % of our submitted scores sit above the threshold. We applied **one** threshold fitted on
a 30/70-weighted dev mix. Clean and noisy evidently want different operating points: clean a
higher one, noisy a lower one.

That is exactly what contribution #2 proposes, now motivated by our own measurement on real
evaluation data rather than by other groups' published failures.

### Next, in priority order

1. **Condition-aware calibration.** The largest and best-evidenced gain available. Two heads,
   one network, inside the no-ensemble rule.
2. **Recover clean performance.** `sim_prob=0.5` degrades half of all offline training items;
   lowering it, or excluding clean-matched items, should recover clean without costing noisy.
3. Finish the Exp-1 queue (chunked scoring, layer selection, LoRA, PCL).
4. The independent fairseq reference is now less urgent — we have a real external number.

---

## 🎯 Submission 2 — Codabench #977858 — **beats the baseline**

Exp-1.1 step 5600 + 3-chunk whole-utterance scoring.

| | Clean | Noisy | **Weighted** |
|---|---:|---:|---:|
| Submission 1 (step 2400, 4.03 s) | 78.72 | 67.18 | 70.64 |
| **Submission 2 (step 5600, 3 chunks)** | **86.17** | 66.86 | **72.65** |
| Official baseline | 91.47 | 64.36 | 72.50 |
| **vs baseline** | −5.30 | **+2.50** | **+0.15** |

Rank 102 → 99.

### Multi-chunk scoring is worth +7.45 on clean, ~0 on noisy

Clean +7.45, noisy −0.32. The asymmetry is explicable: the baseline scores only the first
4.03 s of a ~7 s median utterance, and clean clips carry usable evidence throughout, while
degraded clips are degraded everywhere. Free — no retraining.

(Confounded with the better checkpoint, dev 0.7164 → 0.7321. The clean jump is too large to
be explained by a 0.016 dev improvement alone, so most of it is the chunking.)

### The harness predicts real scores, twice now

| submission | dev remapped | real | error |
|---|---:|---:|---:|
| 1 | 71.64 | 70.64 | 1.00 |
| 2 | 73.21 | 72.65 | 0.56 |

**We can iterate on dev without spending submissions.** That is worth more than either score.

### Where the remaining gap is

Clean is still 5.30 below the baseline. Closing it while keeping our noisy gives
`0.3 × 91.47 + 0.7 × 66.86 = 74.24`. On top of that, Exp-1.2's dev results suggest
per-condition calibration is worth roughly +0.065, and condition accuracy reached **0.969**.
