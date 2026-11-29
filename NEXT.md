# Next — the one-line plan

**Deadline: final phase Nov 9 → Nov 16, 2026. ~4 weeks from 2026-10-11.**

## The stack

| Slot | Pick | One-line reason |
|---|---|---|
| **Frontend** | `facebook/wav2vec2-xls-r-300m` | Wins every frozen comparison; best under transmission codecs (13.5% avg); 2B buys nothing |
| **Layers** | `{6, 7, 17, 19}` — not the last | 4.59% cross-domain vs much worse for last-layer or all-layer averaging |
| **Adaptation** | LoRA r=16 + **MLDG** meta-learning | Best published OOD result: 5.30 vs 8.84 full FT, and **2× lower seed variance** |
| **Backend** | **AASIST** (already vendored) | Only backend with published graceful degradation under AEC/NS/AGC/VAD |
| **Training** | **PCL paired consistency** (offline↔online) | Organizers' own method on this dataset; 3 groups converged on it in 2026; zero inference cost |
| **Augmentation** | RawBoost → codec+packet-loss → **WebRTC AGC+VAD** → MUSAN non-speech+RIR | Evidence-ranked; AGC/VAD do more damage than codecs |
| **Calibration** | Monotone remap fit on simulated-noisy dev, weighted 30/70 | Metric reads 0.5, so pick the operating point; monotone transforms can't move ranking |
| **Final** | Multi-seed + **weight averaging** (SWA) | Explicitly legal; fixed threshold rewards stability over peak |
| **Co-primary** | `facebook/wav2vec2-large-robust` | **Only checkpoint with 8 kHz telephone pretraining** (Switchboard+Fisher) — channel-matched to RTC. English-only, but spoofing cues sit in low/mid layers where language matters least. Genuinely undecided vs XLS-R: settle it in E3 |
| **Ablation B** | Omnilingual wav2vec 2.0 300M | **Byte-identical architecture to XLS-R-300M** (24L/1024/4096/16h, 317,390,592 params) but **4.3M h / 1,239 langs vs 436k h / 128** — ~10× the data, Apache-2.0, untested for spoofing |

> Both ablations are **one-string swaps** — same `Wav2Vec2Model` class, same shape, same LoRA config,
> same backend. Ablation B is the highest-upside cheap experiment available: if 10× pretraining data
> transfers to spoofing, it is a free win and a paper contribution; if not, that is a publishable
> negative result. Official weights ship via Meta's `omnilingual-asr` repo (fairseq2);
> `ylacombe/omniASR_W2V_300M_SSL` is a community HF mirror — **verify it against the official
> checkpoint before trusting it**.

**Ruled out:** WavLM (+13pp EER under VoIP codec while *less* uncertain) · w2v-BERT 2.0 & Whisper (mel discards phase) · XLS-R 1B/2B (no OOD gain) · any ensemble (banned).

## The order

0. **Unblock HF access** — fix token scope, confirm which account is approved. Everything else is downstream. ⛔ **critical path**
1. **Build `harness/`** — exact Macro-F1 @ 0.5, 30/70 weighting, ECE, grouped splits. Needs no data.
2. **Build `augment/` + a simulated-noisy dev set** — the 70% of the score that has no training data.
3. **Reproduce the baseline (~72.5 weighted)** — proves loader, scoring and packaging before trusting any number.
4. **Swap in XLS-R-300M + layer selection + LoRA** — select on **degraded** dev, never clean.
5. **Add PCL paired consistency** using `data/meta/*_offline_online_pairs.csv`. ← the differentiator
6. **Calibrate** on the simulated-noisy dev; track ECE beside Macro-F1.
7. **Run seeds, average weights**, freeze the recipe.
8. **Submit** — a handful of confirmation runs, not 120. `scripts/` validates ID coverage before zipping.

## Standing rules

- Train on train. Tune on dev. **Progress and eval are write-only** — never read back for tuning, selection or analysis.
- **Never select anything on clean or in-domain dev.** True for backends, layers and checkpoints alike.
- Single model at submission. Weight averaging yes, score fusion no.

Full reasoning: [docs/ARCHITECTURE_SURVEY.md](docs/ARCHITECTURE_SURVEY.md) · rules: [docs/RULES.md](docs/RULES.md) · strategy: [PLAN.md](PLAN.md)

---

# Next experiment — GPU and the run queue

## GPU: rent a single 24 GB card, not an A100

| | |
|---|---|
| **Card** | One **RTX 4090** (or A10G / L4). 24 GB is plenty — XLS-R-300M is 317M params and LoRA r=16 trains ~3.6M of them |
| **Disk** | **≥100 GB** — dataset is ~22 GB compressed, ~45 GB extracted, plus checkpoints |
| **Cost** | ~$0.40–0.70/hr on Vast/RunPod. ~5–7 h per 30-epoch run ⇒ **$3–5 a run**, **$30–50** for the whole queue |
| **Rent when** | **Only after HF access lands.** Steps E0–E1 below are CPU-only — do not pay for an idle box |
| **Env** | Python 3.10 · `pip install torch --extra-index-url https://download.pytorch.org/whl/cu121` · `cython` + `numpy==1.26.4` **before** fairseq |

The 2B plan implied an A100/H100. The evidence killed the 2B plan, so the compute bill
collapses with it. **Spend the surplus on seeds, not on a bigger card.**

## The run queue — one line each

| # | Experiment | Success criterion |
|---|---|---|
| **E0** | **Degraded dev set + exact metric** — CPU, no data needed for the metric half | Macro-F1 @ 0.5 w/ 30/70 reproduces the baseline's published 72.50 once scores exist |
| **E1** | **Augmentation chain**: RawBoost → codec+packet-loss → WebRTC AGC+VAD → MUSAN `noise/`+`music/`+RIR | Each stage independently switchable; assert `musan/speech/` is never loaded |
| **E2** | **Reproduce the baseline** — vendored XLSR+AASIST, unchanged | ~72.5 weighted on progress. If not, the bug is yours, not theirs. **Gate: do not proceed until this passes** |
| **E3** | **Frontend bake-off + layer probing** — XLS-R-300M vs `wav2vec2-large-robust` vs Omnilingual-300M, each with probed layers vs last-layer vs all-layer | All three are architecturally identical (24L/1024/4096/16h) so this is three one-string swaps. Decided on **degraded** dev. Expect the clean-best config to lose |
| **E4** | **LoRA r=16 + MLDG** replacing full fine-tune | Beats E2 on degraded dev **and** cuts seed-to-seed σ |
| **E5** | **PCL paired consistency** on `*_offline_online_pairs.csv` | The differentiator. Organizers got 7.33 → 5.81 EER with it |
| **E6** | **Calibration** — fit the monotone remap on degraded dev, weighted 30/70 | ECE down, Macro-F1 @ 0.5 up, without the ranking changing |
| **E7** | *(folded into E3)* — frontend choice is an experiment, not a prior | — |
| **E8** | **Seeds + weight averaging**, freeze | Variance down; legal under FAQ Q10 |

**E0 and E1 start today — they need no GPU and no dataset access.** They are also the 70 % of the
score that has no training data, so they are not filler while you wait; they are the main event.
