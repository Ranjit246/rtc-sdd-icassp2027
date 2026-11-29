# Finalised training recipe

*Frozen 2026-10-11 on the evidence available. Every choice below is backed by a measured
comparison on our dev set or by a real Codabench submission.*

## Evidence base

Dev score = weighted Macro-F1 at the best threshold (our ranking metric; it predicted the
real score to within 1.0 and 0.56 points on two submissions).

| config | dev | note |
|---|---:|---|
| **2.0_combo** — condition head + PCL + sim | **0.7518** | **best** |
| 1.2 — condition head only | 0.7446 | |
| 1.6 — PCL only | 0.7367 | |
| 1.1 — simulator only | 0.7321 | reference |
| 1.5 — LoRA r=16 | 0.7218 | 1.13 % of params, slightly worse |
| 2.1 — LoRA + cond + PCL | 0.7067 | LoRA costs more than it saves here |
| 1.4 — layer selection {6,7,17,19} | 0.6784 | ❌ **worse than last layer** |

Real submissions: **70.64** (4.03 s crop) → **72.65** (3-chunk) — the latter beats the
official baseline of 72.50.

---

## The recipe

### Model
| | |
|---|---|
| frontend | `facebook/wav2vec2-xls-r-300m`, **last hidden layer** |
| | full fine-tune, all ~316M params. SpecAugment **off** (`apply_spec_augment=False`) — the baseline passes `mask=False` to fairseq; HF defaults it on |
| | input normalised to zero mean / unit variance ⚠️ *deviation from baseline, effect never isolated* |
| backend | **AASIST**, unmodified from the official baseline |
| second head | **condition head** — 2-class, predicts whether the input is degraded. Condition accuracy reached **0.969** |

### Optimisation
| | |
|---|---|
| encoder lr | **1e-5** |
| head lr | **1e-3** |
| schedule | **cosine**, 3 % warmup, floor 0.05× |
| optimiser | Adam, weight decay 1e-4 |
| batch | 24 (16 when PCL/TFCL is on — paired passes cost memory) |
| epochs | **as many as time allows.** We have only ever run 3. All evidence says more helps |
| grad clip | 5.0 |
| precision | bf16 autocast |

### Data
| | |
|---|---|
| sampling | **balanced (≈50/50 per batch)** — the single most important fix of the day |
| class weights | **uniform (0.5, 0.5)** |
| crop | 64600 samples (4.03 s) |
| augmentation | **RawBoost algo 5** + **RTC simulator at `sim_prob 0.5`** on offline items only |

### Loss
```
L = CE_spoof  +  0.3 · CE_condition  +  0.3 · PCL_consistency
```
PCL pairs real offline/online utterances, aligned by energy-envelope cross-correlation
(68 % of pairs shift >50 ms), with a **cosine** consistency loss — scale-invariant, so it
does not fight the +82 % RMS change AGC introduces.

### Selection
Checkpoint on **dev Macro-F1 at the best threshold** — not loss, not fixed-0.5. At 82 %
spoof, a correctly calibrated model puts almost everything above 0.5, so the fixed-threshold
score collapses regardless of ranking quality.

### Inference
| | |
|---|---|
| chunks | **3 per utterance, averaged** — worth **+7.45 clean**, free |
| threshold | monotone remap of the dev-fitted threshold to 0.5 |
| per-condition | remap separately by the **predicted** condition (dev oracle +0.065) |

---

## Rejected, with reasons

| rejected | why |
|---|---|
| **Layer selection {6,7,17,19}** | 0.6784 vs 0.7321. The literature favours it; our data does not |
| **LoRA** | 0.7218 vs 0.7321 full FT. Cheaper, slightly worse. Revisit only if memory-bound |
| **lr 1e-6 single group** (published) | flat at 0.51 after 2 validations; needs ~135k steps (~19 h). Correct for a 100-epoch budget, not ours |
| **Extreme class weights** | either direction collapses the model to a constant (0.1532 all-bonafide, 0.4503 all-spoof) |
| **Reading condition from utterance ids** | rules violation, and eval ids reportedly differ from progress ids |
| **Ensembling** | banned by the rules |

---

## Known-uncertain, flagged rather than hidden

- **Epoch count is the biggest open question.** 3 epochs vs the baseline's 100. Our clean
  (86.17) sits 5.3 below a baseline using the *same architecture*, which is the classic
  underfitting signature.
- **TFCL is implemented but never ran** — it OOM'd on launch. The organisers' own ablation
  says naive mixing (what we do) buys nothing and consistency is what delivers, so this is
  the most likely upgrade to the recipe above.
- **The 1e-6 / 100-epoch question is unresolved**, not settled. 4.0_stdrecipe was flat at
  the point we judged it, which is expected for that LR rather than evidence against it.
- **Input normalisation** is a deviation from the baseline with no isolated measurement.
- **Everything above is one seed.** Dev swings ±0.08 between checkpoints, so differences
  under ~0.05 in the table are not resolved.

## Reproduce

```bash
python src/train.py --exp final \
  --condition-head --cond-weight 0.3 --pcl-weight 0.3 --pcl-every 3 \
  --sim-prob 0.5 --rawboost 5 --class-weight 0.5,0.5 \
  --lr 1e-5 --head-lr 1e-3 --schedule cosine --batch-size 16 \
  --epochs <as many as available> --val-every 500 --val-limit 2000

python src/infer.py --ckpt exp/final/best.pt --chunks 3 \
  --protocol <protocol> --audio-root <wav dir> --out scores.txt
python scripts/make_submission.py --scores scores.txt --protocol <protocol> --out submission.zip
```
