# RTCFake Data Audit — 2026-10-11

First inspection after dataset access was granted. **Both questions open since the 2026-10-03
baseline audit are now answered**, and one of them changes the plan.

Protocols and manifests are downloaded to `data/rtcfake/` (gitignored — official data, CC-BY-NC,
not redistributable). Audio tarballs are **not** downloaded: ~22 GB compressed / ~45 GB extracted
against ~32 GB free locally. They go straight to the GPU box.

---

## 1. Protocol format

```
train_label.txt   offline/en/Train_000000.wav bonafide      75,785 lines
dev_label.txt     offline/en/Dev_000000.wav   bonafide      15,204 lines
progress.txt      clean/online/zh/Progress_000000.wav       30,279 lines
```

Train/dev paths are `{offline|online}/{en|zh}/Split_NNNNNN.wav`.

## 2. ❗ Answer to open question (a): platform and generator labels do NOT exist

**There is no platform or generator information anywhere in the protocols or the paths.** The only
fields are split, offline/online, language and a serial number. The paper's G01–G10 generator IDs
and P01–P07 platform IDs are **not** exposed in the released challenge data.

**Consequence: the gradient-reversal / domain-adversarial head has no labels to reverse on.**
Q3 of the paper plan, as originally written, cannot be run on platform identity.

**This vindicates promoting PCL paired consistency to the primary method** — it needs only the
offline↔online pairing, which *is* provided, and reaches platform invariance without platform labels.

## 3. Class balance — and the baseline's weighting over-corrects ~2×

| Split | bonafide | spoof | ratio |
|---|---:|---:|---|
| train | 14,353 | 61,432 | **1 : 4.28** |
| dev | 2,849 | 12,355 | 1 : 4.34 |

The baseline uses `CrossEntropyLoss(weight=[0.1, 0.9])` — a **1 : 9** correction for a **1 : 4.28**
imbalance, inherited verbatim from ASVspoof2019 LA.

> **Correction to the 2026-10-03 audit.** I flagged this weighting as "likely wrong and actively
> costly" and implied it was backwards. It is **directionally correct** — bonafide is genuinely the
> minority class and is the fragile one under Macro-F1 — but it **over-corrects by roughly 2×**.
> Inverse-frequency would be `[0.19, 0.81]`. Treat the exact value as a tunable to sweep on degraded
> dev, not as a bug to "fix" to a specific number.

## 4. Language and split composition

| | offline/en | offline/zh | online/en | online/zh |
|---|---:|---:|---:|---:|
| train bonafide | 1,500 | 5,963 | 1,422 | 5,468 |
| train spoof | 7,499 | 23,698 | 7,133 | 23,102 |

**Chinese is ~2.7× English.** Language *is* in the train/dev path, so language-balanced batching or
a language-invariant objective is legal (it is training data, not evaluation metadata).

## 5. Offline↔online pairs — the PCL substrate

`meta/train_offline_online_pairs.csv`, columns `offline_id,online_id`, paths prefixed `train/`.

| | count |
|---|---:|
| rows (= all offline utterances) | 38,660 |
| **with a real online partner** | **37,125** |
| with an **empty** `online_id` (unpaired) | 1,535 |
| dev rows | 7,739 |

All 38,660 offline and 37,125 online IDs resolve against `train_label.txt` once the `train/` prefix
is stripped. **1,535 offline utterances have no transmitted counterpart** — the PCL consistency term
must skip them and fall back to plain CE, or they will silently contribute a zero/garbage loss.

## 6. ⚠️ The progress protocol discloses condition AND language

```
clean/online/zh/Progress_000000.wav
noisy/online/en/Progress_0000NN.wav
```

| subset | count | share |
|---|---:|---:|
| clean / zh | 17,942 | 59.3 % |
| clean / en | 6,511 | 21.5 % |
| **noisy / zh** | **4,091** | 13.5 % |
| **noisy / en** | **1,735** | 5.7 % |
| **noisy total** | **5,826** | **19.2 %** |

So the Codabench example IDs were real, not illustrative — **for the progress set**. FAQ Q12 says the
*evaluation* protocol will not disclose condition or language.

Two consequences:

1. **Rules.** Branching on these path components is forbidden (analysis of evaluation data). Unchanged.
2. **Engineering.** The progress and eval protocols appear to have **different path formats**. Any
   code that parses condition or language out of the path will **break on the eval set**. Treat
   utterance IDs as opaque strings end-to-end — now a correctness requirement, not just a rules one.

### The sharpest number here

**5,826 noisy utterances — 19.2 % of the progress set — carry 70 % of the score.** A clean-subset
improvement is worth roughly a quarter of the same improvement on noisy, per utterance. Every
modelling decision should be weighted accordingly.

## 7. Still to verify when the audio lands

- Sample rate, bit depth, duration distribution (drives crop length and multi-chunk scoring)
- Whether `progress.txt` ordering must be preserved in the submission
- Speaker overlap between train and dev (for grouped CV)
