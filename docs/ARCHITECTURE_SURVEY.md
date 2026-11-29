# Speech Anti-Spoofing Architectures, Year by Year — and What to Pick for RTC-SDD

> Compiled 2026-10-11 from a four-track literature survey (SSL encoders; detector backends;
> frontend-comparison ablations; 2025–26 robustness SOTA). Every claim is sourced.
> Numbers across papers are **not** strictly comparable — checkpoint averaging, RawBoost
> config, seed selection and crop length all differ. Treat rankings as indicative.

---

## Part 1 — The frontend track (SSL speech encoders)

| Year | Model | Input | Params | Pretraining | Why it mattered |
|---|---|---|---|---|---|
| 2020 | **wav2vec 2.0** | raw | 95M/317M | 960 h en | Contrastive over quantised latents; started everything |
| 2020 | XLSR-53 | raw | 317M | 56k h, 53 langs | First multilingual wav2vec2 |
| 2021 | **HuBERT** | raw | 95M–964M | 60k h en | Masked prediction of k-means IDs |
| 2021 | `wav2vec2-large-robust` | raw | 317M | + **8 kHz Switchboard/Fisher** | Only mainstream ckpt with real telephone-channel exposure |
| 2021 | **WavLM** | raw | 95M/317M | 94k h, ~en | **Utterance mixing + DNS noise, predict clean** — denoising is the objective |
| 2021 | **XLS-R** | raw | 300M/1B/**2B** | 436k h, 128 langs | The anti-spoofing workhorse |
| 2022 | data2vec / 2.0 | raw | — | — | Self-distillation of contextual latents |
| 2022 | Whisper encoder | **mel** | 1.5B | 680k h weakly-sup | Not SSL; ASR-supervised |
| 2023 | MMS | raw | 300M/1B | 1400+ langs | ❗ CC-BY-NC |
| 2023 | **w2v-BERT 2.0** | **mel** | 580M | **4.5M h** | MIT licence; dominates 2024–25 papers |
| 2024 | **XEUS** | raw | 577M | 1M h, 4000+ langs | **Only encoder with a true dereverberation objective** ❗ CC-BY-NC-SA |
| 2024 | NEST | mel | — | — | Noise-robust by design, but **12.5 Hz** output |
| 2025 | **Omnilingual wav2vec 2.0** | raw | 1B/3B | **4.3M h** | Largest public speech SSL encoder; Apache-2.0 |
| 2026 | USAD 2.0, SPEAR, JASPER, S-JEPA | mixed | — | — | Distillation-based; inherit their teachers' ceiling |

### The one hard constraint: raw waveform vs mel

**Mel discards phase irrecoverably.** That is an information bound, not a modelling preference.
Vocoder artifacts live substantially in phase and sub-millisecond waveform structure, so for this
task the raw-waveform family has a structural advantage that no amount of backend design recovers.

Raw: wav2vec2, XLSR-53, XLS-R, `wav2vec2-large-robust`, HuBERT, WavLM, MMS, XEUS, Omnilingual w2v.
Mel: **w2v-BERT 2.0**, Whisper, BEATs, Dasheng, NEST, OWSM, USAD, SPEAR.

> ⚠️ `facebook/w2v-bert-2.0` is **not** a waveform model, despite a large fraction of 2024–25
> deepfake papers describing it as a wav2vec2 descendant. Verified from its
> `preprocessor_config.json`: `SeamlessM4TFeatureExtractor`, `num_mel_bins: 80`.

### Layer choice matters as much as model choice

Phonetic content peaks mid-stack and *decays* at the top as the model abstracts toward its
pretraining target. Anti-spoofing work consistently finds **low/mid layers best** — layer 5 of
XLSR-53 beat SincNet frontends at 0.31 % EER on ASVspoof2019 LA. This is why XLSR-SLS
(learned layer weighting, ACM MM 2024) works: using only the last layer wastes the signal.

---

## Part 2 — The backend track (detectors)

| Year | System | Frontend | 19LA | 21LA | 21DF | ITW |
|---|---|---|---:|---:|---:|---:|
| 2019 | LCNN + A-softmax (STC) | LFCC/CQT | 1.86 | – | – | – |
| 2021 | RawNet2 | raw/sinc | 4.66 | 5.31 | 22.38 | 33.94 |
| 2021 | RawGAT-ST | raw/sinc | 1.06 | – | – | – |
| 2021 | **AASIST** (297K) | raw/sinc | 0.83 | ~11.5 | ~21.1 | – |
| **2022** | **XLSR + AASIST** | XLS-R 0.3B | 0.22 | **0.82** | **2.85** | ~11.2 |
| 2023 | XLSR-Conformer | XLS-R | – | 0.97 | 2.58 | 8.3 |
| 2024 | XLSR-Conformer + TCM | XLS-R | 0.19 | 1.03 | 2.06 | 7.79 |
| 2024 | XLSR-SLS | XLS-R all layers | 0.23 | 2.86 | 1.92 | 7.45 |
| 2025 | XLSR-Mamba | XLS-R | 0.42 | **0.93** | 1.88 | 6.71 |
| 2025 | **Nes2Net-X** (511K) | XLS-R / WavLM | – | 1.73 | **1.65** | **5.52** |
| 2025 | Fake-Mamba | XLSR | – | 0.97 | 1.74 | 5.85 |
| 2026 | **XLSR-MamBo-3-Hydra** | XLSR | – | 0.81 | **1.70** | **4.97** |
| 2026 | HyperPotter (ICML) | XLS-R | 0.23 | 3.94 | 1.78 | 5.72 |
| 2026 | E-Branchformer disentangled | XLS-R 300M | – | 0.88 | 1.85 | 6.30 |

**2022 is the inflection point.** Swapping the sinc frontend for XLS-R took ASVspoof21-LA from
11.47 % to 0.82 % and 21-DF from 24.42 % to 2.85 %. Everything since is refinement.

---

## Part 3 — The finding that reframes everything

### Clean performance does not predict degraded performance

From **TFCL** (Xue et al., ACM MM 2026, arXiv 2607.17761) — the same group as the RTC-SDD
organisers — measuring EER through a WebRTC **AEC → NS → AGC → VAD** cascade:

| Model | Clean | Echo | AEC | Noisy | NS | AGC | VAD |
|---|---:|---:|---:|---:|---:|---:|---:|
| AASIST (no SSL) | 0.83 | 10.23 | 5.20 | 17.55 | 15.22 | 43.56 | 47.11 |
| XLSR-AASIST | 0.23 | 2.20 | **2.34** | 6.31 | 5.81 | 12.70 | 22.20 |
| XLSR-TCM | 0.23 | 5.44 | **17.61** | 25.37 | 22.73 | 30.46 | 38.41 |
| XLSR-Nes2Net | **0.17** | 3.75 | 4.17 | 7.02 | 6.91 | 14.41 | 24.83 |
| XLSR-MultiConv | 0.87 | 6.09 | 6.59 | 8.78 | 8.18 | 14.40 | **16.83** |
| **TFCL** (XLSR-AASIST) | 0.55 | **1.77** | **2.19** | **3.87** | **3.91** | **4.84** | **9.78** |

Read the TCM row against the AASIST row. **Identical clean EER (0.23), 7.5× apart under AEC.**
And XLSR-MultiConv is the *worst* clean performer and the *best* non-TFCL system under VAD.

**Implication: never select a backend on clean dev.** This is the single most actionable
finding in the whole survey, and it is why `harness/` must simulate degradation from day one.

### AGC and VAD are the killers — not codecs

Everyone's instinct (mine included) is to optimise the codec chain. The data says AGC
(destroys level cues) and VAD (temporal misalignment) do far more damage. The challenge FAQ
explicitly permits open-source WebRTC AEC/NS/AGC simulation, so build those stages.

### Paired consistency loss is the convergent result of 2026

Three independent groups, three different degradations, all beating naive mixed training:

| Method | Degradation | Result |
|---|---|---|
| **PCL** (RTCFake, ACL Findings 2026) | RTC platform transmission | 7.33 → **5.81** EER |
| **TFCL** (ACM MM 2026) | WebRTC AFE cascade | 17.39 → **9.78** EER at VAD |
| **PCL-NET** (arXiv 2610.07216) | neural codecs | 28.67 → **12.77** EER |

RTCFake's offline↔online pairing exists *precisely* to enable this, and PCL is the
organisers' own published method on this exact dataset. It is also **training-time only, zero
inference cost** — unusually valuable when ensembles are banned.

### The standard recipe collapses under real transmission

- **RTCFake**: detectors trained on ASVspoof2019 / DFADD / ASVspoof5 / CodecFake / SpoofCeleb
  and six others all collapse to **33.95–50.28 % EER** on RTC audio — near chance.
- **RADAR 2026**: baseline SSL-AASIST (wav2vec2 + AASIST, 318M) scores **42.6 % EER** under
  media transformations. Teams reached 5.10 %.

In-domain training with consistency objectives recovers to ~5–6 %. **Training strategy, not
architecture, is what closes the gap.**

---

## Part 4 — Evidence on frontend choice specifically

> **Correction (2026-10-11).** An earlier version of this file recommended **XLS-R-2B**, leaning
> on Schäfer & Neu (2025) ("frontend size mattered more than backend"). A controlled-ablation
> survey shows that is the **minority position**. The recommendation below is reversed.

### Scaling the frontend does NOT help

The only direct 0.3B/1B/2B sweep — Kang et al., arXiv 2402.17127, AASIST backend fixed,
ASVspoof19 LA, each frontend given its own best layer config:

| Frontend | Params | min t-DCF | EER % |
|---|---:|---:|---:|
| XLSR-53 | 317M | 0.0083 | 0.26 |
| XLS-R 0.3B | 317M | 0.0093 | 0.29 |
| **XLS-R 1B** | 965M | **0.0063** | **0.22** |
| XLS-R 2B | 2162M | 0.0098 | 0.30 |

**1B is best; 2B is worse than 0.3B.** (Single runs on a near-saturated in-domain set, so read
it as "no benefit from 2B", not "2B is significantly worse.")

Corroborating, from **RAPTOR** (arXiv 2603.06164, 14 cross-domain benchmarks, pooled EER under
a single global threshold — the closest published analogue to a fixed-threshold metric):

| System | Params | Pooled EER |
|---|---:|---:|
| **mHuBERT-Final** | **100M** | **11.11** |
| mHuBERT-Iter2 | 100M | 11.72 |
| MoLEX | 376M | 12.40 |
| W2V2-AASIST | 317M | 12.46 |
| ResembleAI-2B (commercial) | 2000M | 12.74 |

A 100M encoder beats a 2B commercial one. Spoof-SUPERB likewise finds wav2vec2 Large ≈ Base
(28.65 vs 28.45 mean EER — no gain). The sole dissent is Ge & Yamagishi (arXiv 2506.21090),
where 2B > 1B **zero-shot** — but the ranking reverses after fine-tuning.

**Conclusion: nobody has found a large out-of-domain win from 2B.** Pretraining recipe and
layer choice dominate parameter count.

### The ranking flips on whether the encoder is frozen

- **Frozen → XLS-R-300M wins consistently** across five independent studies.
- **Fine-tuned → WavLM-Large often wins**, though XLS-R still wins in others.

### ⚠️ WavLM is the wrong choice *for this task*

This reverses my earlier enthusiasm for WavLM's denoising pretraining objective. From RAPTOR's
test-time-augmentation analysis, ΔEER on In-the-Wild under **VoIP-codec** perturbation:

| System | ΔEER | Aleatoric uncertainty |
|---|---:|---:|
| mHuBERT-Iter2 | **+0.38** | 0.321 |
| W2V2-AASIST | +1.83 | 0.227 |
| **WavLM-Base+** | **+13.14** | 0.214 |
| **WavLM-Base** | **+13.88** | 0.274 |

WavLM degrades **~35× more** than mHuBERT under codec perturbation **while reporting lower
uncertainty** — it is confidently wrong under exactly the degradation this challenge applies.
For a fixed-0.5-threshold metric, overconfident miscalibration under channel shift is the
precise failure mode that destroys Macro-F1. Clean EER cannot see it.

### XLS-R is the best-evidenced choice under transmission codecs

Spoof-SUPERB (arXiv 2603.01482, ICASSP 2026), average EER over ASVspoof5 codec conditions C01–C11:

| Frontend | Avg codec EER |
|---|---:|
| **XLS-R** | **13.5 %** |
| UniSpeech-SAT | 14.0 % |
| WavLM Large | 18.1 % |
| SSAST | 28.8 % |
| APC (generative) | 33.3 % |
| FBANK | 49.8 % |

Same paper under noise+reverb: XLS-R degrades least (+7.4), generative-objective models collapse
(TERA +31, Mockingjay +34). Dao et al. (arXiv 2606.08669) agree on the telephony-degraded
ASVspoof21 LA-Hidden condition: XLS-R **8.21**, WavLM 14.74, wav2vec2 19.49, HuBERT 33.47.

⚠️ **Conflicting evidence exists** and is worth knowing: Daumain et al. find XLS-R *worst* on
Codecfake (5.48 vs HuBERT-Large 1.57). But that measures detecting **neural-codec-synthesised
speech**, not detection **under codec transmission** — a different task. Yours is the latter.

### Tuning: LoRA + a domain-generalisation objective is the best published OOD result

Meta-learned LoRA (arXiv 2502.10838), XLSR-AASIST, 6 corpora, **5 seeds**:

| Variant | Trainable | Avg EER | Seed σ |
|---|---:|---:|---:|
| Full fine-tune | 317.8M | 8.84 | ±0.71 |
| Frozen (AASIST only) | 447K | 12.22 | ±1.83 |
| LoRA r=16 | 3.59M | 7.91 | ±2.82 |
| **LoRA r=16 + MLDG** | **3.59M** | **5.30** | **±0.37** |

**40 % relative improvement over full fine-tuning at 1.1 % of the parameters — and 2× lower
seed variance.** That variance reduction is worth as much as the mean improvement when the
metric reads a fixed threshold.

Caveat: Daumain et al. find plain LoRA ~1.9 pp *worse* than unfreezing. The honest reading is
**LoRA alone ≈ full fine-tuning; LoRA + MLDG or MoE routing > full fine-tuning.** Fully frozen
is clearly worst *unless* paired with explicit layer selection.

### Layer selection is worth more than model size

Universal finding: **not the top layers.** Early-to-mid dominate; the deepest are actively
harmful. Beheshti et al. (arXiv 2606.30791), identical 1.34M classifier, frozen backbones:

| Backbone | Selected layers | Cross-domain avg EER | ITW |
|---|---|---:|---:|
| **XLS-R-300M** | {6, 7, 17, 19} | **4.59 %** | **4.58 %** |
| WavLM Large | {7, 8, 9, 10} | 7.14 % | 9.68 % |
| XLSR-53 | {14, 17, 20, 21} | 8.91 % | 13.01 % |

Two layers (one mid, one late) recover most of the benefit. Indices are backbone-specific —
re-probe if you change encoders.

**And: in-domain EER is anti-correlated with config quality.** Beheshti's *worst* cross-domain
configs (25.28 % CD-Avg) had the *best* in-domain dev EER (0.20–0.39 %). This is the same
lesson as Part 3, now at the layer level: **never select on in-domain validation EER.**

---

## Part 5 — The recommendation

### Frontend: **XLS-R-300M**, with layer selection — not 2B

| Decision | Rationale |
|---|---|
| **XLS-R-300M** | Wins every frozen comparison; best-evidenced under transmission codecs (13.5 % avg); never worse than mid-pack fine-tuned |
| **Not 2B** | Direct sweep shows no gain; RAPTOR shows 100M beating 2B on pooled EER |
| **Not WavLM** | +13 pp ΔEER under VoIP-codec perturbation while *less* uncertain — confidently wrong under your exact degradation |
| **Not w2v-BERT 2.0 / Whisper** | Mel input discards phase irrecoverably |
| **Layers {6,7,17,19}, not the last** | 4.59 % vs much worse for last-layer or all-layer averaging |
| **LoRA r=16 + MLDG** | Best published OOD result, 40 % better than full FT, 2× lower seed variance |

This is a **large budget reduction**. The evidence says the money does not belong in a 2B
frontend. Spend it on more seeds (variance reduction is directly valuable here), a wider
augmentation sweep, and the consistency-loss ablations the paper needs.

**Two cheap ablations, both one-string swaps:**

1. **`facebook/wav2vec2-large-robust`** — the only mainstream checkpoint pretrained on 8 kHz
   Switchboard/Fisher telephone speech, untested for spoofing.
   > ⚠️ **Downgraded 2026-10-11.** Measurement of the real pairs shows RTC platforms are
   > **wideband** — bandwidth drops only 1.3 % (7789 → 7688 Hz), not to telephone band. Its
   > distinguishing advantage was narrowband-channel exposure, so the channel-match argument
   > largely evaporates. Keep as an ablation; **no longer co-primary**.
   > See [RTC_MEASUREMENT.md](RTC_MEASUREMENT.md).
2. **Omnilingual wav2vec 2.0 300M** (Meta, Nov 2025, arXiv 2511.09690) — verified **byte-identical
   architecture** to XLS-R-300M: 24 layers, 1024 hidden, 4096 FFN, 16 heads, **317,390,592 params**,
   raw waveform, 50 Hz, Apache-2.0. The only difference is the weights: **4.3M hours across 1,239+
   languages** vs XLS-R's 436k hours / 128 languages. Same `Wav2Vec2Model` class, so the LoRA
   config, backend and (approximately) layer indices all transfer unchanged.

Both are untested for anti-spoofing as far as this survey found — which makes either outcome
publishable.

> **`wav2vec2-large-robust` deserves co-primary status, not ablation status.** It is
> architecturally identical to XLS-R-300M (verified: 24L / 1024 / 4096 / 16 heads, same norm
> settings), so the trade is exactly one axis: **436k h across 117 languages incl. `zh`** versus
> **8 kHz Switchboard + Fisher telephone-channel exposure, English only**.
>
> The case against it is language coverage on bilingual eval data. The case *for* it is that the
> spoofing signal demonstrably lives in **low/mid layers** — XLSR-53 layer 5, Beheshti's
> {6,7,17,19}, Daumain truncating WavLM to 13 layers on the stated grounds that "anti-spoofing
> relies on low-level acoustic artefacts, not linguistic content." If that holds, language
> coverage matters *less* than it looks and channel match matters *more* — on a task that is
> entirely about transmission channels.
>
> XLS-R's edge is five independent frozen-comparison wins plus Spoof-SUPERB's codec table — but
> all of it on ASVspoof-family data, which is mostly English and not RTC-transmitted. **Evidence
> from the wrong distribution is a weak prior. Settle it empirically in E3.** Omnilingual ships officially through Meta's `omnilingual-asr` repo (fairseq2);
`ylacombe/omniASR_W2V_300M_SSL` is a community HF mirror and should be checksummed against the
official weights before use.

### Backend: **AASIST**, selected on degraded dev

Unchanged from Part 3. XLSR-MamBo and HyperPotter top clean leaderboards but have never been
tested under a WebRTC cascade. AASIST has published graceful-degradation evidence and is what
both organiser papers use. Nes2Net is a defensible lighter alternative.

### Training: PCL/TFCL paired consistency

Unchanged — the convergent 2026 result, the organisers' own method, training-time only.
Note it composes naturally with MLDG: both are generalisation objectives over a dual-path setup.

### Augmentation, evidence-ranked

1. **RawBoost** — alone beats MUSAN+RIR ~3× on ITW (7.97 vs 23.04)
2. **Codec + packet loss** — closes the ADD-C gap from +5.30 EER to ≈0
3. **WebRTC AGC + VAD** — the actual killers (Part 3), explicitly permitted
4. **MUSAN non-speech + RIR** on top
5. **PCGrad** — ~25 % of iterations show clean/augmented gradient conflict; up to 18.69 % relative gain

### Calibration

Unchanged, and now better motivated: monotone transforms cannot move EER (arXiv 2606.21584), so
the operating point needs its own measurement. Avoid AS-norm (ITW 11.2 → 60.2 %) and
prior-sensitive pseudo-label calibration (RTCFake eval is ~5:1 spoof-skewed).

> ⚠️ One recommendation in the source survey — "consider ensembling a non-speech audio encoder
> such as BEATs" — is **forbidden here**. Score-level fusion of multiple models violates the
> no-ensemble rule. Noted so it is not revived later.

---

## Part 6 — What this changes in PLAN.md

1. Frontend **stays XLS-R-300M** — but gains **probing-based layer selection** ({6,7,17,19})
   and **LoRA r=16 + MLDG** instead of the baseline's full fine-tune. Scaling to 1B/2B is
   explicitly *not* supported by the evidence.
2. **Never select on clean or in-domain dev** — true at the backend level (Part 3) and at the
   layer level (Part 4). The harness must simulate degradation before any selection happens.
3. **PCL/TFCL paired consistency is promoted to the primary method**, ahead of the
   gradient-reversal head (less strongly supported, and may lack platform labels anyway).
   It composes with MLDG — both are generalisation objectives over a dual-path setup.
4. Augmentation gains an explicit **AGC + VAD** stage; RawBoost is confirmed as load-bearing.
5. Calibration is reframed: monotone transforms can't move ranking metrics, so the operating
   point needs its own measurement, and AS-norm is ruled out.
6. **Budget shifts from model size to seeds.** LoRA+MLDG halves seed variance, and a fixed
   threshold rewards stability — so run more seeds and average weights (legal) rather than
   buying a bigger frontend.
7. **WavLM is ruled out** for this task on codec-perturbation grounds, despite its attractive
   denoising pretraining objective.

## Key sources

RTCFake arXiv 2604.23742 (ACL Findings 2026) · TFCL arXiv 2607.17761 (ACM MM 2026) ·
PCL-NET arXiv 2610.07216 · RADAR arXiv 2605.09568 · ASVspoof 5 arXiv 2408.08739 / 2601.03944 ·
Spoof-SUPERB arXiv 2603.01482 · Threshold-transfer audit arXiv 2606.21584 ·
PCGrad arXiv 2509.20682 · MoE-LoRA arXiv 2509.13878 · WavLM-LoRA arXiv 2606.25328 ·
Nes2Net arXiv 2504.05657 (IEEE TIFS) · XLSR-MamBo arXiv 2601.02944 · AASIST arXiv 2110.01200 ·
SSL+AASIST arXiv 2202.12233 · AT-ADD arXiv 2608.14249
