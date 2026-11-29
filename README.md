# rtc_sdd_icassp_challenge

Work for the **RTC-SDD Challenge** (Speech Deepfake Detection in Real-Time Communication),
an ICASSP 2027 Signal Processing Grand Challenge.

Detect AI-generated speech **after it has been transmitted through real communication
platforms** (Zoom, WeChat, QQ, DingTalk, Lark, VooV, Telegram), where platform-side noise
suppression, AGC, codecs and packet loss degrade the artifacts detectors normally rely on.

- Challenge: https://www.junxue.tech/rtc-sdd-challenge/
- Data: [RTCFake](https://huggingface.co/datasets/JunXueTech/RTCFake) (gated — see below)
- Official baseline: https://github.com/JunXue-tech/RTC-SDD
- Submission: Codabench

## Status: archived

Development stopped before the final evaluation phase (deadline 2026-11-16) for personal
reasons, so no final-phase submission was made. Everything below is from the **progress**
phase. The code, simulator, harness and full experiment log are published as-is; the
planning documents (PLAN, NEXT, STATUS, BRIEF) are kept as they were during the competition.

## Results and evidence

Challenge score = `0.3 × Macro-F1(clean) + 0.7 × Macro-F1(noisy)` at a fixed 0.5 threshold, ×100.

### Progress leaderboard

| Run | Recipe | Clean | Noisy | **Score** |
|---|---|---:|---:|---:|
| Official baseline | XLS-R + AASIST | 91.47 | 64.36 | 72.50 |
| Submission 1 (Codabench #977270) | XLS-R-300M + AASIST, RTC-simulator training, dev-fitted threshold | 78.72 | 67.18 | 70.64 |
| Submission 2 (Codabench #977858) | same, later checkpoint + 3-chunk whole-utterance scoring | 86.17 | 66.86 | 72.65 |
| **Exp-1** | XLS-R-300M + MamBo-3 backend, bucket-mixed simulator data, GPU RawBoost, condition head, paired consistency | — | — | **80.47** |
| Exp-2 | Exp-1 + label smoothing 0.1 + midpoint threshold grid | — | — | 78.04 |
| Exp-3 | Omnilingual wav2vec 2.0 300M + 70/30 dev split | — | — | 76.00 |

Exp-1 is the best result: **+7.97 over the official baseline**. Per-subset numbers were only
recorded for the first two submissions ([docs/EXP_LOG.md](docs/EXP_LOG.md)). Exp-1 is
reproducible from [configs/exp1.env](configs/exp1.env) via `run_exp1.sh`. Exp-4
(`configs/exp4.env`) was configured but not completed.

### Findings backed by measurement

1. **A validated RTC transmission simulator.** From 400 real before/after transmission pairs in
   the training data, the platforms raise level by +82 % (AGC), cut energy above 6 kHz by
   ~30 % and do *not* band-limit to telephone bandwidth. `augment/rtc_chain.py` (noise
   suppression → AGC/DRC → Opus → VAD trim → level) falls inside the real interquartile range
   on **5/5** measured axes ([docs/RTC_MEASUREMENT.md](docs/RTC_MEASUREMENT.md)):

   | metric | real median | simulated |
   |---|---:|---:|
   | RMS level | +94.0 % | +81.3 % |
   | crest factor | −15.4 % | −14.5 % |
   | energy >6 kHz | −29.8 % | −27.9 % |
   | bandwidth | −1.6 % | 0.0 % |
   | duration | −0.4 % | −2.3 % |

   A stage ablation by fidelity showed that packet-loss simulation made the chain *less*
   faithful (dev z 0.192 without it vs 0.345 with), so it is off by default. The codec stage
   matters most (dev z 0.821 without it).
2. **Simulator training transfers to real transmitted audio.** On the 70 %-weighted noisy
   subset, Submission 1 beat the baseline (67.18 vs 64.36), and the clean/noisy gap shrank
   from 27.1 to 11.5 points.
3. **The local harness predicts the leaderboard.** The dev score after threshold remapping
   predicted the real score to within **1.00** and **0.56** points on the two submissions where
   both were recorded, so model selection could happen on dev without spending submissions or
   touching evaluation data. The raw fixed-0.5 dev score would have been off by ~10–12 points.
4. **Whole-utterance scoring is free accuracy.** The baseline scores only the first 4.03 s of
   ~7 s utterances. Scoring 3 chunks added **+7.45 on clean** with no retraining.
5. **Label smoothing did not help.** Exp-2 (LS 0.1, plus a finer threshold grid) scored
   2.4 points below Exp-1.
6. **Dataset facts not in the official docs** ([docs/DATA_AUDIT.md](docs/DATA_AUDIT.md)): no
   platform or generator labels exist; class balance is 1 bonafide : 4.28 spoof; the noisy
   clips are 19 % of the test set but carry 70 % of the score.

### Tests

`harness/test_metric.py` (exact challenge metric, ECE, threshold search) passes:
`cd harness && python test_metric.py`. `augment/test_acoustic.py` needs the MUSAN/ESC-50
noise corpora on disk (`scripts/setup_vm.sh` downloads them).

## Task

One spoof-likelihood score in `[0,1]` per utterance; submission is a two-column
`utterance_id score` file.

**Metric:** Macro-F1 over spoof and bonafide at a **fixed 0.5 threshold**, scored separately
on a clean and a noisy subset and combined as `0.3 * F_clean + 0.7 * F_noisy`.

Two properties dominate the design:

1. **The 70 %-weighted noisy subset has no training data.** Noise exists only in the
   evaluation set, so most of the score depends on augmentation built from scratch.
2. **The threshold is fixed.** Calibration under distribution shift matters as much as
   ranking quality — and conditions are not disclosed per utterance, so a *single* operating
   point must serve both subsets.

Evaluation generalizes to unseen speakers, unseen generators and unseen RTC platforms.

## Data discipline

Train on train. Tune on dev. **Progress and final evaluation data are never used for tuning,
model selection, calibration, pseudo-labeling or analysis** — only for submitting scores.
The fitness function is `harness/`, not the leaderboard. See
[PLAN.md](PLAN.md#data-discipline--strict-non-negotiable) for what this rules out in practice.

## Start here

| Document | What it covers |
|---|---|
| [docs/RULES.md](docs/RULES.md) | **Complete official rules, all 14 FAQs, metric, submission format, dates** |
| [docs/EXP_LOG.md](docs/EXP_LOG.md) | **What each experiment did, including what failed and why** |
| [STATUS.md](STATUS.md) | **What is done and what is next, one line each** |
| [NEXT.md](NEXT.md) | **The one-line plan: which model, what order** |
| [docs/RTC_MEASUREMENT.md](docs/RTC_MEASUREMENT.md) | **What RTC transmission measurably does — fits the simulator to evidence** |
| [docs/NOVELTY.md](docs/NOVELTY.md) | **What is actually novel vs already published — the ICASSP contribution** |
| [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md) | First inspection of the real protocols: class balance, pairs, what labels exist |
| [docs/ARCHITECTURE_SURVEY.md](docs/ARCHITECTURE_SURVEY.md) | Year-by-year architecture survey 2019-2026 and the frontend/backend recommendation |
| [PLAN.md](PLAN.md) | Strategy, architecture, augmentation pipeline, timeline, paper plan |
| [docs/BASELINE_AUDIT.md](docs/BASELINE_AUDIT.md) | Audit of the official baseline + dataset, 2026-10-03 |

## Layout

```text
baseline/    official baseline, fetched by scripts/fetch_baseline.sh (not committed)
data/        RTCFake + manifests (gitignored)
src/         model, training, inference
harness/     grouped splits, simulated-noisy dev, exact metric
augment/     acoustic layer + RTC chain + RawBoost
configs/     experiment configs
scripts/     data prep, submission packaging
results/     scores, ablations, figures (gitignored)
docs/        audit, paper draft, notes
```

## Data access

RTCFake is **manually gated**. Access requires completing the official challenge registration
first, then filing a Hugging Face access request whose details match that registration exactly.
Approval is normally within 24 h. Nothing here runs without it.

The dataset is ~22 GB compressed (train 13.7 / progress 5.6 / dev 2.7 GB) and roughly 45 GB
extracted. `data/` is gitignored and the data must not be redistributed.

## Baseline

The official baseline is **not included** (upstream has no licence). `src/` imports its AASIST
backend and RawBoost at runtime, so fetch it first:

```bash
bash scripts/fetch_baseline.sh   # clones JunXue-tech/RTC-SDD @ bb68fcb into baseline/
```

See [baseline/UPSTREAM.md](baseline/UPSTREAM.md). It does **not** install as pinned:
`requirements.txt` specifies `torch==2.5.1+cu121` with no `--extra-index-url`, fairseq is
pinned to a git SHA, and the XLS-R checkpoint path is hard-coded in both model files.
[docs/BASELINE_AUDIT.md](docs/BASELINE_AUDIT.md) lists the fixes; the exact environment used
here is `env/requirements-sdd.lock`, and `scripts/setup_vm.sh` rebuilds it on a fresh GPU VM.

## Licence

Code in this repository is MIT-licensed ([LICENSE](LICENSE)), except:

- `src/mambo/` — vendored from [saki-ciallo/XLSR-MamBo](https://github.com/saki-ciallo/XLSR-MamBo)
  (MIT, [src/mambo/LICENSE](src/mambo/LICENSE)); `src/mambo/modules/hydra/` carries its own
  copyright headers (Hwang et al., from state-spaces/mamba).
- RTCFake data is gated and must not be redistributed; none of it is in this repository.
