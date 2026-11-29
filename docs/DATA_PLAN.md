# Final data plan

*Every number below is measured from the actual dataset, not assumed.*

## What we have

| | train | share |
|---|---:|---:|
| total | 75,785 | |
| bonafide | 14,353 | **18.9 %** |
| spoof | 61,432 | **81.1 %** |
| offline (pre-transmission) | 38,660 | 51.0 % |
| online (post-transmission) | 37,125 | 49.0 % |
| english / chinese | 17,554 / 58,231 | 23.2 % / 76.8 % |

Four buckets, which is what the sampler actually works with:

| bucket | clips |
|---|---:|
| offline bonafide | 7,463 |
| online bonafide | 6,890 |
| offline spoof | 31,197 |
| online spoof | 30,235 |

## Two mismatches to fix

| | what the data gives | what the score wants |
|---|---:|---:|
| bonafide : spoof | 19 : 81 | **50 : 50** (else the model predicts a constant) |
| noisy : clean | 25 : 75 at `sim_prob 0.5` | **70 : 30** (the metric's own weighting) |

## The plan

**Target mix: 50/50 bonafide:spoof, 70/30 noisy:clean.**

Sampled with `src/sampler.py` (`BucketCycleSampler`), which keeps a shuffled cycle per
bucket rather than drawing i.i.d., so **no clip is ever discarded**:

| bucket | role | % of batch | seen/epoch | full pass |
|---|---|---:|---:|---:|
| offline bonafide | **real, degraded** | 35 % | 3.55× | 1.00 ep |
| online bonafide | real, clean | 15 % | 1.65× | 1.00 ep |
| offline spoof | **fake, degraded** | 35 % | 0.85× | 1.18 ep |
| online spoof | fake, clean | 15 % | 0.38× | 2.66 ep |

Verified realised mix: **50.3 % bonafide, 70.0 % from offline**.

### Why "noisy" must come from offline, "clean" from online

- **Noisy is manufactured**: clean speech → environmental noise → simulated transmission.
  That is the order the dataset was built in. Online audio has already been through a real
  platform; transmitting it again compounds artifacts the evaluation set never has.
- **Clean should be online**, because the evaluation clean subset is clean-*online* —
  transmitted, just without added noise. Using offline audio as "clean" would train on a
  condition that does not appear in the evaluation at all.

### Degradation applied to the offline buckets

`augment/pipeline.py`, validated 5/5 against real paired transmission:

```
clean speech
  → acoustic layer   reverb + one of {office, coffee, echo, rain, footsteps, keyboard}
  → RTC chain        noise suppression → AGC/DRC → Opus → VAD trim → level normalise
  → RawBoost         algo 5
```

Vary every draw: noise type, SNR, room, codec bitrate. The same clip seen 3.55× per epoch
should never be degraded identically twice.

**Packet loss is off** — measured; including it made the simulator *less* faithful
(dev-pair fidelity 0.192 with it off vs 0.345 at 0–6 %).

## The risk, stated plainly

**Real + noisy is 7,463 unique clips carrying 35 % of every batch.** Over 100 epochs that is
~355 passes over the same recordings. Augmentation varies each pass, but the underlying
speech does not. This is the most likely place for the plan to overfit, and it is also the
most important bucket.

**Mitigation:** run **60/40** as a comparison — it drops that oversampling from 3.55× to
3.05× while still weighting noisy far above the current 25 %. Decide on dev.

## Test it on dev, not on submissions

The harness has predicted the real leaderboard score twice:

| submission | dev predicted | real | error |
|---|---:|---:|---:|
| #1 | 71.64 | 70.64 | **1.00** |
| #2 | 73.21 | 72.65 | **0.56** |

Note it was the **remapped** dev score that predicted well. The raw fixed-0.5 dev score for
#2 was 60.85 — it would have under-predicted by twelve points.

So 70/30 vs 60/40 vs the current 25/75 can be ranked on dev at no submission cost. With 118
progress and only 10 final submissions left, that is worth more than any single result.

## Not permitted, for the record

- MUSAN `speech/` — banned (FAQ Q7). `augment/acoustic.py` asserts it is never loaded.
- Resynthesising official bonafide into new spoof — banned (FAQ Q11).
- Sending official data through real RTC platforms — banned. Local simulation is explicitly
  endorsed (FAQ Q5).
- Reading condition or language from evaluation utterance ids — forbidden. Bucket membership
  above comes from *training* ids, which is permitted.
