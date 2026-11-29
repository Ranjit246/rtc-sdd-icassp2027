# What is actually novel here — the ICASSP contribution

*Written 2026-10-11 against the four-track survey in `docs/ARCHITECTURE_SURVEY.md`.
The point of this document is to stop us writing a paper that already exists.*

---

## 1. What is NOT novel — do not claim these

| Idea | Who already did it |
|---|---|
| Paired offline/online consistency loss | **Three groups in 2026**: PCL (RTCFake, ACL Findings), TFCL (ACM MM), PCL-NET (arXiv 2610.07216) |
| RawBoost / codec / packet-loss augmentation | ADD-C (EUSIPCO 2025), RADAR 2026, ASVspoof 2021 winners |
| Probing-based SSL layer selection | Beheshti et al., arXiv 2606.30791 |
| LoRA + meta-learning for generalisation | arXiv 2502.10838 |
| MoE-LoRA frontend adaptation | arXiv 2509.13878, MoLEx (ASRU 2025) |
| Gradient reversal on channel/corpus identity | IDFE (IWBF 2026); precursor arXiv 2104.01320 |
| Mamba / hypergraph / E-Branchformer backends | XLSR-Mamba, HyperPotter (ICML 2026), arXiv 2609.08948 |
| Frontend comparison for spoofing | Spoof-SUPERB (ICASSP 2026) |
| Weight averaging / SWA | Standard |

**Our planned system is a strong engineering stack built from these. That wins the challenge.
It is not, by itself, a paper.**

> To be explicit: **Exp-1 (XLS-R + layer selection + LoRA + PCL) contains no novelty, and is
> not meant to.** It is the competitive system. **Exp-2 (frontend swap) is a table, not a
> contribution.** The paper is sections 2b, 3 and 4.

---

## 2. The gap the survey actually exposed

Three independent findings point at the same hole:

1. **Threshold transfer fails catastrophically and nobody has fixed it.** arXiv 2606.21584
   (preprint, *not peer-reviewed*) audits it: an SSL-AASIST at **0.21 % in-domain EER** transfers
   to In-the-Wild at **39.5 % HTER, rejecting 78.7 % of genuine speech**. It proves any strictly
   increasing score transform **cannot change EER**, audits seven unlabeled test-time corrections
   and finds **none improves EER by more than 1 % relative**. AS-norm with an unlabeled cohort is
   catastrophic (**11.2 % → 60.2 % EER**). Pseudo-label calibration helps on balanced data
   (39.5 → 24.4 % HTER) but **degenerates to 50 % HTER at a 96 % spoof prior**.
   **It diagnoses the problem. It does not solve it.**

2. **The field's own organisers say calibration is now the bottleneck.** ASVspoof 5: several
   highly discriminative systems posted **actDCF ≈ 1.0 and Cllr > 1 bit** — worse than a coin
   flip as a likelihood ratio. The organisers suggest calibration-sensitive metrics may need to
   become primary.

3. **Where a fixed-threshold metric was actually used, threshold policy decided the ranking —
   and nobody studied it.** AT-ADD Track 1 (Macro-F1, same shape as ours): the winner used a
   **fixed** threshold; others used dev-tuned, class-specific or "scene-specific" thresholds and
   placed lower. The organisers conclude the **decision rule** matters as much as representation.
   **No method paper exists for any of it.**

Add the mechanism nobody has explained: **RAPTOR** shows WavLM degrading **+13 pp EER** under
VoIP-codec perturbation **while reporting *lower* aleatoric uncertainty** — confidently wrong,
and invisible to clean-condition evaluation.

> **The gap: there is no method that produces a well-calibrated operating point under unseen
> channel degradation without target labels.** Existing options need target labels (unavailable),
> or use unlabeled target statistics (AS-norm — catastrophic), or assume a stable class prior
> (degenerate under skew — and RTCFake's eval is ~5:1 spoof-skewed).

---

## 2b. ❗ The contribution we had already built and undersold

**A measurement-calibrated RTC simulator, validated against real paired transmission.**

Everyone who simulates RTC degradation faces the same unanswerable question: *how do you
know your simulation resembles the real thing?* Almost nobody can answer it, because almost
nobody has the same utterance before and after a real platform.

| Work | Simulates RTC? | Validated against real transmission? |
|---|---|---|
| RTCFake (organisers) | no — uses real platforms | n/a |
| TFCL (ACM MM 2026) | yes, WebRTC AEC/NS/AGC/VAD | **no** — no paired real data |
| ADD-C (EUSIPCO 2025) | yes, codec + packet loss | **no** |
| RADAR 2026 | yes, a specified recipe | **no** |
| PCL-NET (arXiv 2610.07216) | yes, neural codecs | **no** |

RTCFake ships 37,125 real offline/online pairs, so we **can** answer it — and the organisers
did not use the pairing this way themselves. `augment/validate_chain.py` fits each stage to
measured statistics and confirms the simulated output lands inside the real p25–p75 band on
**5/5 axes** (RMS, crest factor, >6 kHz energy, bandwidth, duration).

Two things make this publishable rather than mere engineering:

- **It produced a correction others would adopt.** The platforms are **wideband** (bandwidth
  −1.3 %), so RADAR 2026's 8 kHz resampling and 300–3400 Hz band-limiting are wrong for this
  setting. Anyone copying that recipe injects a distortion the data does not contain.
- **It caught a silent failure.** PyAV ignored the Opus encoder options, stripping ~91 % of
  the >6 kHz band against a ~30 % target — invisible without ground truth to check against,
  and catastrophic for a task whose evidence lives in that band.

**Status: already built and validated.** This is contribution #1; the calibration method
below is #2.

---

## 3. The proposed contribution

### Self-Conditioned Calibration — the detector predicts its own degradation, then picks its operating point

**One sentence:** add an auxiliary head that predicts the *degradation condition* from the audio,
and use that prediction to select among calibration maps fitted on simulated degradations of the
labelled development set — giving a per-condition operating point with **no target labels, no
target-set statistics, and no second model**.

**Why it should work:**

- Predicting *degradation* is a far easier task than predicting *spoofing*, so the auxiliary head
  is reliable where the primary decision is not.
- The failure being fixed is **per-condition score-distribution shift**, which is exactly what a
  single global threshold cannot absorb and what the 2606.21584 audit measures.
- Calibration maps are fitted on **our own simulated** degradations of labelled dev data — so it
  sidesteps every failure mode of unlabeled target-statistic methods.
- It is **one network with two heads**, so it stays inside the challenge's no-ensemble rule — a
  constraint worth stating explicitly in the paper, since it rules out the obvious alternative.

**What makes it novel, precisely:** condition-conditional calibration has never been proposed for
anti-spoofing. The nearest neighbours are Fosafer's undocumented "scene-specific thresholds" in
AT-ADD (a leaderboard entry, no method paper) and generic temperature scaling (which 2606.21584
proves cannot move ranking metrics). Nobody conditions the operating point on a **self-predicted**
condition.

### Experiments (all of which we build anyway)

| Comparison | Purpose |
|---|---|
| Global fixed threshold at 0.5 | The baseline everyone uses |
| Temperature scaling on clean dev | The standard that provably cannot fix ranking |
| Temperature scaling on *simulated-noisy* dev | Our own stronger baseline |
| AS-norm with unlabeled target cohort | The published catastrophic case |
| **Self-conditioned calibration (ours)** | The method |
| Oracle per-condition threshold | Upper bound — how much is left on the table |

Report **Macro-F1 @ 0.5 and ECE together**, split clean vs noisy and seen vs unseen platform.
The 30/70 weighting makes the noisy column the one that matters.

### Why it fits ICASSP in 2 pages

One idea, one table, one reliability diagram. The motivation is already established by published
failures, so the related-work burden is light — which is what a 2-page format needs.

---

## 4. The second contribution — and it came from a beginner's question

**"If we force the model to give the same answer before and after Zoom, isn't that just ASR?"**

That question identifies the method's real failure mode, and **nobody has characterised it.**
Synthesis artifacts live in high-frequency detail; the platform's denoiser attacks the same
high-frequency detail. So "be invariant to the platform" and "ignore the evidence" **overlap**.
Past some consistency weight λ, paired-consistency training must start erasing the artifacts it
depends on.

The organisers swept λ in a figure but never analysed *what* is lost. TFCL implicitly concedes the
point by replacing hard MSE with a softer CKA similarity — but does not say why.

**Contribution: characterise the consistency-vs-evidence tradeoff.** Sweep λ, and at each point
report detection performance *and* a measure of how much artifact-bearing high-frequency
information survives in the representation. Predicted result: a non-monotone curve with a clear
optimum, and evidence that the optimum shifts with how aggressively the platform denoises.

This is a clean analysis result, it explains an existing method's hyperparameter, and it is the
natural **OJSP extension** if the calibration paper is the 2-page ICASSP submission.

---

## 5. Honest risk assessment

- **The calibration contribution is contingent on clean and noisy score distributions actually
  differing enough to matter.** If they nearly coincide, the method is a no-op and there is no
  paper. **This is testable early and cheaply** — measure the per-condition score histograms as
  soon as a baseline model exists. Do that before committing to the paper.
- The condition head's accuracy bounds the gain. If clean-vs-noisy is not separable from audio,
  fall back to soft weighting over conditions rather than hard selection.
- 2606.21584 is a **preprint**. Verify its claims independently rather than citing them as
  settled; if it is published by January, so much the better for the motivation.
- Four weeks to the final submission. The paper deadline is **2027-01-07**, well after — so the
  challenge system is the priority and the paper is written from its ablations, not instead of them.

---

## 6. The cheap third option, if a safe extra table is wanted

Beheshti et al. explicitly list **"apply LoRA to the probing-selected layers only"** as untested
future work, and no frozen-encoder + selective-LoRA hybrid has been published. We are building
both halves anyway, so the ablation is nearly free. It is incremental — a table, not a paper —
but it is a legitimate "first to report this" line.
