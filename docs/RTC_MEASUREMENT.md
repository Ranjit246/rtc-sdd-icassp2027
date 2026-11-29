# What RTC transmission actually does — measured, not guessed

*2026-10-11. 400 random offline/online pairs from the training set, via
`scripts/measure_rtc_effect.py`. Training data only.*

The dataset ships the **same utterance before and after** a real platform, so the
transformation can be measured directly. This is the evidence the augmentation simulator
should be fitted to.

| metric | offline | online | change |
|---|---:|---:|---:|
| duration (s) | 6.98 | 6.70 | **−4.0 %** |
| **RMS level** | 0.0742 | 0.1351 | **+82.1 %** |
| crest factor | 7.00 | 6.11 | −12.7 % |
| spectral centroid (Hz) | 1672 | 1538 | −8.0 % |
| bandwidth (Hz) | 7789 | 7688 | −1.3 % |
| energy >4 kHz | 0.1166 | 0.0946 | −18.9 % |
| **energy >6 kHz** | 0.0372 | 0.0261 | **−30.0 %** |

---

## Five findings, in order of how much they change the plan

### 1. AGC is the single largest effect — level rises 82 %

Median RMS nearly doubles, and crest factor drops 12.7 %. That is automatic gain control
plus dynamic-range compression: quiet material pulled up, peaks flattened. **Any simulator
that does not normalise and compress level is missing the biggest thing the platform does.**

Consistent with the TFCL finding that AGC is among the most damaging stages — and it was
invisible to us until measured.

### 2. High frequencies lose ~30 % of their energy — exactly where the artifacts live

Median retention above 6 kHz is **71.4 %** (p5 56.7 %, p95 89.0 %). Noise suppression and
codec quantisation are stripping the band that carries vocoder phase incoherence and
spectral-envelope over-smoothing. **This is the mechanism by which RTC breaks detectors**, now
quantified on the actual data.

### 3. ⚠️ The platforms do NOT band-limit to telephone bandwidth

Bandwidth falls only **1.3 %** — 7789 Hz to 7688 Hz. These are **wideband** channels, not
narrowband telephony.

**Two consequences, both corrections to earlier plans:**

- **Do not simulate 8 kHz resampling or 300–3400 Hz band-limiting.** RADAR 2026's recipe
  includes both; copying it wholesale would inject a distortion this dataset does not contain.
- **It weakens the case for `wav2vec2-large-robust`.** Its distinguishing advantage was 8 kHz
  Switchboard/Fisher telephone pretraining — but the target channel is wideband, so the
  channel-match argument largely evaporates. Keep it as an ablation; **do not treat it as
  co-primary any more.**

### 4. Timing shifts affect 68 % of pairs — and this breaks naive paired consistency

Median duration delta is −29 ms, but **68.2 % of pairs shift by more than 50 ms**, and the
5th percentile is **−898 ms**. VAD trimming and jitter concealment move the audio in time.

**Implication for PCL:** a frame-wise MSE between offline and online representations would be
comparing misaligned frames for two thirds of the data. **This is why the organisers pooled
within phoneme boundaries before computing the consistency loss** — the phoneme segmentation is
an *alignment* device, not a linguistic one. Any reimplementation must solve alignment
(phoneme pooling, DTW, or TFCL's soft cross-attention) or the loss is mostly noise.

### 5. Utterances are ~7 s; the baseline scores 4.03 s of them

Offline duration: p5 **2.6 s**, median **7.0 s**, p95 **9.2 s**. The baseline crops to 64600
samples (4.03 s) at both train and eval, so it **discards roughly 40 % of the median utterance
at inference** and never random-crops during training. Both backends accept variable length
(verified), so chunked full-utterance scoring is available and cheap.

---

## The simulator this implies

Ordered to match the real pipeline (noise is added before transmission — confirmed by the
dataset construction description):

```
clean speech
  → ACOUSTIC LAYER
      RIR convolution (echo/reverb)
      additive non-speech noise: keyboard, footsteps, rain, office, coffee shop
  → RTC CHAIN                               ← fit these to the table above
      noise suppression        target: ~70 % of >6 kHz energy retained
      AGC + dynamic-range compression  target: RMS ↑ ~80 %, crest ↓ ~13 %
      codec (Opus/SILK, WIDEBAND — no 8 kHz downsampling)
      packet loss + concealment
      VAD-style trimming       target: >50 ms shift on ~68 % of items
  → RawBoost
```

Each stage independently switchable, so the ablation table for the paper falls out of the
implementation rather than needing a separate experiment.

## Validation we can do that most teams cannot

Because the real pairs exist, the simulator can be **validated against measurement**: apply it
to offline audio and check the resulting statistics land in the measured ranges above. If
simulated-online does not look like real-online on these seven metrics, the simulator is wrong
and we know *before* spending GPU time. That check belongs in `augment/` as a test.

---

## Simulator validation — 2026-10-11

`augment/rtc_chain.py` now reproduces real transmission on **5/5 measured axes**
(`augment/validate_chain.py`, 150 held-out pairs; pass = simulated median inside the
real p25–p75 band):

| metric | real p25 | real median | real p75 | **simulated** | |
|---|---:|---:|---:|---:|:--|
| RMS level | +58.5 % | +94.0 % | +110.3 % | **+81.3 %** | PASS |
| crest factor | −25.8 % | −15.4 % | −6.4 % | **−14.5 %** | PASS |
| energy >6 kHz | −34.5 % | −29.8 % | −25.2 % | **−27.9 %** | PASS |
| bandwidth | −3.1 % | −1.6 % | 0.0 % | **0.0 %** | PASS |
| duration | −3.6 % | −0.4 % | +0.7 % | **−2.3 %** | PASS |

### Two bugs the validation caught that guessing would not have

**1. PyAV silently ignored the Opus encoder options.** `cutoff=6000` and `cutoff=20000`
produced byte-identical behaviour, and the codec stripped **~91 % of the >6 kHz band** on
HF-rich material against a measured target of ~30 %. Three different PyAV option-passing
APIs all failed the same way. Replaced with `ffmpeg 9.0.2 + libopus` called as a
subprocess, where `cutoff` is demonstrably honoured (6 kHz → −84 %, 12 kHz+ → −36 %).

**2. The first single-file test was misleading.** `Train_000000` happens to be
HF-poor (hf6 = 0.013 vs a 0.044 median), so the broken codec looked fine on it (−29.6 %)
while costing −91 % on typical material. **Always validate on a sample, never one file.**

### Calibration of each stage

| stage | measured contribution | tuned to |
|---|---|---|
| noise suppression | −3.3 % hf6 on clean input | SNR-driven; strips HF only once the acoustic layer adds noise |
| AGC + DRC | −14.7 % crest | ratio 1.5, soft knee 10 dB, threshold 0.6 × peak |
| Opus | −32 % hf6 @ 48 kbps, −13.5 % @ 64 kbps | **40–64 kbps**, `cutoff=20000`, `application=voip` |
| packet loss + PLC | +1.5 % hf6 (adds broadband discontinuity) | 0–6 % loss |
| VAD trim | −2.1 % duration | energy gate + boundary jitter |
| level normalise | sets final RMS | applied **last**, so later stages cannot undo it |

Note the ordering fix: level normalisation was originally inside the AGC stage, where the
codec, PLC and VAD stages subsequently disturbed it. It now runs last, as a receive-side
AGC would.

---

## Stage ablation by fidelity — 2026-10-11

`augment/fidelity.py` scores a simulator against real transmission across **12 axes**
(level, dynamics, four frequency bands, spectral flatness, modulation depth, zero-crossing
rate, duration). Score = mean |median(sim Δ) − median(real Δ)| / IQR(real Δ); **lower is
better, 0 is exact**.

Crucially this enables a test no other RTC-simulator work can run: **fit on the training
pairs (2 platforms), score on the dev pairs (3 platforms)** — a genuine unseen-platform
generalisation test for the simulator itself, and the closest proxy available for the four
evaluation platforms we are never allowed to measure.

| variant | train z | train in-IQR | **dev z** | **dev in-IQR** |
|---|---:|---:|---:|---:|
| v1 wideband only | 0.352 | 9/12 | 0.353 | 8/12 |
| v2 + narrowband tail | 0.367 | 9/12 | 0.345 | 8/12 |
| ablate: no NS | 0.410 | 8/12 | 0.391 | 8/12 |
| ablate: no AGC | 0.479 | 7/12 | 0.452 | 7/12 |
| ablate: no codec | **0.852** | 5/12 | **0.821** | 6/12 |
| ablate: no VAD | 0.364 | 9/12 | 0.401 | 8/12 |
| **ablate: no PLC** | **0.328** | 9/12 | **0.192** | **11/12** |

### ❗ Packet-loss simulation was making the chain *less* faithful

Dev fidelity is monotone in the loss rate:

| packet loss | train z | dev z | dev in-IQR |
|---|---:|---:|---:|
| **off** | 0.328 | **0.192** | **11/12** |
| 0–1.5 % | 0.307 | 0.255 | 10/12 |
| 0–3 % | 0.333 | 0.281 | 10/12 |
| 0–6 % | 0.367 | 0.345 | 8/12 |

RTCFake was captured over a **local two-PC rig with a virtual audio device and OBS**, so the
real audio carries no packet-loss signature. Simulating it adds damage the evaluation data
does not contain.

**TFCL, ADD-C and RADAR all simulate packet loss. None could check whether it belonged.**
We could, and for this dataset it does not. `plc` now defaults to `False`; the stage remains
available for robustness experiments.

This is the same failure mode as RADAR's 8 kHz resampling: a reasonable-sounding stage,
copied by convention, that does not match the target data.

### What the ordering says

**The codec does the work** (removing it: 0.852). Then **AGC** (0.479), then **noise
suppression** (0.410). The network contributes nothing measurable. For this dataset the
transformation is *endpoint processing*, not transmission impairment — which is worth stating
plainly, because the challenge's name points attention the other way.

### Cross-platform transfer

Train and dev scores track closely for every variant, so a simulator fitted on two platforms
generalises to a third it never saw. The narrowband tail behaves exactly as intended: slightly
**worse** on train (0.367 vs 0.352, the set it was not needed for) and slightly **better** on
dev (0.345 vs 0.353, which contains an unseen platform).

### Coverage limits, stated plainly

- We can measure **3 of 7 platforms**. P04–P07 appear only in progress/evaluation data, which
  Rule 2 forbids us from analysing.
- There are **no platform labels**, so even within train we see a 2-platform mixture, never
  Zoom and QQ separately.
- Adding one platform (train → dev) shifts 3 of 12 axes by more than 0.5 IQR, so platform
  variation is real and the unseen four may sit further out.
- **Therefore: keep parameter ranges wide.** Tightly fitting the two platforms we can see
  would be overfitting to a 29 % sample of the evaluation conditions.
