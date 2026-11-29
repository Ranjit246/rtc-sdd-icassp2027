# Status — one line each

> **Archived.** This file is a snapshot from 2026-10-11 and was not updated after that.
> Final state is in the README.

*Updated 2026-10-11. Deadline: final submission **Nov 16**, ~4 weeks out.*

## ✅ Done

**Understanding the problem**
- Cloned and line-by-line audited the official baseline (`baseline/`, pinned at `bb68fcb`).
- Scraped and consolidated every rule, all 14 FAQs, the metric and the submission format → `docs/RULES.md`.
- Ran a four-track literature survey, 2019–2026, across SSL encoders, detector backends, frontend ablations and robustness SOTA → `docs/ARCHITECTURE_SURVEY.md`.
- Pulled the leaderboard: baseline **72.50**, leader **98.68**, median 89.9, 98 of 107 teams already past the baseline.
- Identified what is genuinely unpublished and worth a paper → `docs/NOVELTY.md`.

**The data**
- Got dataset access working and downloaded all 21 GB; extracted 75,785 / 15,204 / 30,279 clips.
- Answered both questions open since Oct 3 → `docs/DATA_AUDIT.md`:
  - ❗ **Platform and generator labels do not exist** — the gradient-reversal head has nothing to reverse on.
  - Class balance is **1 bonafide : 4.28 spoof**, so the baseline's `[0.1, 0.9]` over-corrects ~2× rather than being backwards.
- Found that **5,826 noisy clips — 19 % of the test set — carry 70 % of the score**.
- Measured what RTC transmission actually does, from 400 real before/after pairs → `docs/RTC_MEASUREMENT.md`.

**Code that exists and passes tests**
- `harness/metric.py` — the exact challenge score (Macro-F1 @ 0.5, 30/70 clean/noisy), plus ECE, optimal-threshold search and a monotone remap. **12 tests pass.**
- `augment/rtc_chain.py` — simulated transmission: noise suppression, AGC/DRC, Opus, packet loss, VAD trim. **Reproduces real transmission on 5/5 measured axes.**
- `augment/acoustic.py` — the six named noise conditions plus procedural reverb, with a hard guard against the banned MUSAN speech subset. **20 tests pass.**
- `augment/pipeline.py` — the two layers composed in the order the dataset was built.
- `scripts/make_noisy_dev.py` — builds the simulated noisy dev set.

**Infrastructure**
- GPU box set up on a dedicated 369 GB NVMe, self-contained Miniconda, torch 2.5.1+cu121 with CUDA confirmed.
- Nothing system-wide changed and **the GPU has not been touched** — another user's training job is still running on it.

## 🔄 In progress

- **Exp-1.1** — simulator-augmented training, running. Head-to-head against Exp-1.0f
  (identical recipe, no simulator):

  | step | 1.0f remapped | 1.1 remapped | 1.0f clean/noisy gap | 1.1 clean/noisy gap |
  |---|---:|---:|---:|---:|
  | 400 | 0.5503 | 0.5259 | — | — |
  | 800 | 0.5770 | **0.5807** | 0.115 | **0.026** |

  Early read: the simulator closes the clean/noisy gap ~4×, which is what it was built to
  do and matters because the metric forces one threshold across both subsets. Headline
  number is only marginally ahead. Single runs, no seed variance; ECE is *worse* for 1.1
  (0.31 vs 0.27). Not bankable yet.

## ✅ Also done since the first version of this file

- `harness/metric.py` — exact score, 12 tests
- `augment/fidelity.py` + `ablate_stages.py` — 12-axis fidelity, cross-platform test
- `scripts/make_submission.py` — validated packaging, 8 tests, refuses collapsed output
- `scripts/run_fairseq_baseline.sh` — ready, not yet launched (GPU contention)
- **fairseq installed**; HF frontend verified numerically identical (cosine 1.000000)
- Five real bugs found and fixed; one false bug claim corrected

## ⬜ Next

**Blocking everything else**
1. **Get an independent reference number.** Run the official baseline unmodified via
   `scripts/run_fairseq_baseline.sh` to obtain a real ~72.5. Every result so far is relative
   to our own pipeline, and five bugs lived inside it — we currently cannot distinguish a
   genuine gain from the undoing of self-inflicted damage.
2. **Ablate the seven changes.** None is isolated. Balanced sampling looks decisive; input
   normalisation is an untested deviation from the baseline; the rest are unranked.

**Then, the Exp-1 queue**
3. Score the whole ~7 s utterance in chunks instead of the first 4.03 s.
4. Probing-based layer selection `{6,7,17,19}` instead of the last layer.
5. LoRA r=16 + MLDG instead of full fine-tuning.
6. PCL paired consistency — needs an alignment device, since 68 % of pairs shift >50 ms.
7. Fit the calibration remap on degraded dev, weighted 30/70.
8. Seeds and weight averaging; freeze.
9. Submit a handful of confirmation runs — never 120.

**For the paper (deadline 2027-01-07)**
10. Go/no-go: do clean and noisy score distributions actually differ? If not, the
    calibration paper has no subject.
11. Build the self-conditioned calibration head and its comparison table.
12. Sweep the consistency weight λ to characterise the artifact-erasure tradeoff.

## ⚠️ Open risks

- **No independent reference number yet.** The single most important gap.
- **Seven unisolated changes.** Attribution is currently impossible.
- **The simulator's modelling value is unproven.** It reproduces real transmission
  statistically (5/5 axes, 12-axis fidelity); whether that transfers to the real noisy
  evaluation needs a progress submission.
- **Input normalisation is a deviation from the baseline**, not a fix, and its effect is
  untested.
- **Only 3 of 7 platforms are measurable.** The other four appear solely in data the rules
  forbid us from analysing.
- **Shared GPU.** Three other jobs; throughput has swung between 1.4 and 108 utt/s.
- **Four weeks to the final phase**, and no model has yet cleared the 72.5 gate.
