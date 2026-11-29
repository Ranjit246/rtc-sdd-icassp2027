# Where we are — one line each

*Plain-language status, 2026-10-11. Full detail lives in `docs/`.*

---

## What this is

- We detect **AI-generated speech** that has been sent through apps like Zoom, WeChat and QQ.
- Those apps denoise, compress and re-encode audio, which **erases the clues** that normally reveal a fake.
- We output **one number per audio clip**: 0 = real voice, 1 = fake voice.
- Anything above **0.5** counts as "fake" — that cut-off is fixed and we cannot change it.
- Score = **30 % on clean audio + 70 % on noisy audio**, using a measure called Macro-F1.

## Where we stand

- ✅ Dataset access **works now** — protocols downloaded, audio stays on the GPU box (too big for this laptop).
- ✅ Official baseline code cloned, read line by line, and audited.
- ✅ All rules, all 14 FAQs, and a full 2019–2026 literature survey are written up in `docs/`.
- ⬜ **Nothing has been trained yet.** That is the honest status.
- ⏰ Final submissions close **Nov 16** — about four weeks.

## The competition

- The official baseline scores **72.50**; the current leader scores **98.68**.
- **98 of 107 teams already beat the baseline**; the middle of the pack is ~89.9.
- So the baseline is a starting point to verify our code against, not a thing to improve on.
- The top teams have already closed the noisy gap — their noisy score is within ~1 point of clean.

## What the data actually contains

- **75,785 training clips**, 15,204 for tuning, 30,279 to score.
- For every clip there is a **"before transmission" and "after transmission" version, paired up**.
- **1 real voice for every 4.28 fakes** — fakes dominate.
- Audio is **Chinese and English**, roughly 2.7× more Chinese.
- ❗ The data **does not say which app** (Zoom/WeChat/…) or **which AI** made each clip.
- ❗ **5,826 noisy clips — only 19 % of the test set — decide 70 % of the score.**

## The five findings that matter most

1. **Good performance on clean audio tells you nothing** about performance on degraded audio — two systems tied exactly on clean, then differed 7.5× once processing was applied.
2. **Volume control (AGC) and silence-trimming (VAD) damage detectors far more than compression does** — the opposite of where most people focus.
3. **Training on the before/after pairs is the winning technique of 2026** — three research groups found this independently, including the people running this competition.
4. **Bigger models do not help** — a 2-billion-parameter model performed *worse* than a 300-million one, so we save money and use the small one.
5. **Most teams will be miscalibrated**, because the 0.5 cut-off punishes models whose scores sit on the wrong side of it even when their ranking is perfect.

## Traps we have already avoided

- The baseline picks its best model using **clean data only** — exactly the wrong signal.
- The baseline **contains no code to compute the competition's own score**, so we must write it.
- The baseline's dependency list **will not install** as published.
- The standard MUSAN augmentation recipes include a **speech folder that is banned** — using it would disqualify us.
- The test-set filenames leak clean/noisy — **reading them is against the rules** *and* would break on the final set.

---

# The next step

**Build the scoreboard before building the model.** Two pieces, both run on this laptop, no GPU, no cost.

### Step 1 — Write the scoring function (`harness/`)
- Takes a file of predictions, returns the exact competition score.
- Must handle: Macro-F1, the fixed 0.5 cut-off, and the 30/70 clean-noisy split.
- **Why first:** without it we are guessing, and the baseline doesn't provide it.

### Step 2 — Build the fake "noisy" test set (`augment/`)
- The competition's noisy audio exists only in the test set, so **we have to manufacture our own** to practise on.
- Chain: add room echo and background noise → then simulate the app's processing (denoise, volume control, compression, dropped packets).
- Order matters: **noise first, app second** — that is how the real data was made.
- **Why it matters:** this is the 70 % of the score, so it is the main event, not preparation.

### Then, and only then
- Rent one **24 GB GPU** (~$0.40/hr), reproduce the baseline's 72.5 to prove our pipeline is correct, and start experimenting.

> Everything after Step 2 depends on Step 1 being right. If the scoring function is wrong, every
> later decision is made on a wrong number and we will not find out until the leaderboard tells us.

---

# The model, explained simply

## A detector has two halves

- A **listener** turns audio into numbers.
- A **judge** turns those numbers into one verdict: real or fake.

## The listener we picked — XLS-R-300M

- It spent 436,000 hours learning what **real human speech** sounds like.
- It has **never heard a fake** in its life.
- Fakes sound slightly *wrong* against that learned sense of "real" — that wrongness is our signal.
- We use the **300-million** version because the 2-billion version tested **worse**, not better.
- We read its **middle layers**, because its last layer has already thrown the clues away.
- We **freeze almost all of it** and train a tiny add-on called LoRA — cheaper, and it generalises better.
- We will also test a cousin, `wav2vec2-large-robust`, which **learned from telephone calls** — possibly a better match for our problem.

## The judge we picked — AASIST

- It asks *where* the audio is wrong: which frequencies, at which moments.
- We chose it because it **holds up when the app's processing kicks in**, which most alternatives do not.

## The training trick — paired consistency

- Our data has the same sentence **before and after** it went through Zoom.
- We show the model both and **force it to give the same answer to each**.
- That teaches it to **ignore what the app did** and focus only on whether the voice is fake.
- This is the single technique the competition organisers found worked best on this exact data.

---

# Once we are on the GPU — one step, one idea

1. **Set up the box** — Python 3.10, CUDA PyTorch, fairseq. *The baseline's install list is broken; we fix it.*
2. **Download the audio there** — ~45 GB, which is why it never came to the laptop.
3. **Write the scoring function** — the competition's own score; the baseline does not include one.
4. **Build our fake noisy test set** — the real one is hidden, so we manufacture a stand-in to practise against.
5. **Run the baseline untouched** — if we don't get ~72.5, the bug is ours, and we stop until it is fixed.
6. **Swap in our listener and read its middle layers** — first real change, first real gain.
7. **Freeze it and train the LoRA add-on** — cheaper, steadier, and better on audio it has never heard.
8. **Add the paired-consistency trick** — the big one, and the differentiator.
9. **Fix the 0.5 cut-off** — shift our scores so the dividing line lands in the right place.
10. **Train several times and average the models** — allowed by the rules, and it stops results bouncing around.
11. **Submit** — check every filename is present exactly once, then upload.

> **The one rule that governs all of it:** never judge a change on clean audio. We proved two
> systems can tie exactly on clean audio and then differ by 7.5× once the app's processing is
> applied. Every decision gets made on the degraded test set we build in step 4.

---

# The experiments — three tracks

**First, a naming point.** "wav2vec 2.0" is an *architecture*. XLS-R is one set of weights
for it. `wav2vec2-large-robust` and Omnilingual are other sets of weights for the **same**
architecture — we verified all three are identical in shape (24 layers, 1024 wide). So
swapping between them is a one-line change, not a different system.

That gives three tracks:

| Track | What it is | Depends on |
|---|---|---|
| **Exp-1** | Build the system, using XLS-R weights | — |
| **Exp-2** | Swap in other wav2vec2 weights, same recipe | Exp-1 finished |
| **Exp-3** | The novel idea, for the paper | Exp-1 finished |

---

## Exp-1 — Build the system (XLS-R weights)

Each step changes **one thing**, so we always know what caused a change. Everything is
judged on our **simulated noisy test set**, never on clean audio.

| # | Change | Why | Success |
|---|---|---|---|
| **1.0** | Nothing — run the official code | If loading or scoring is broken, every later number is meaningless | ~72.5. **Hard gate: stop if not** |
| **1.1** | Score the whole ~7 s clip, not the first 4 s | The baseline discards ~40 % of each clip at test time | Free gain, no retraining |
| **1.2** | Set class weighting from the measured 1 : 4.28 ratio | The baseline inherited 1 : 9 from a different competition | Better at the fixed 0.5 cut-off |
| **1.3** | Read layers 6, 7, 17, 19 instead of the last | The last layer has discarded the detail that betrays a fake | Clear gain, cheapest real win |
| **1.4** | Freeze the 300 M weights, train a 3 M adapter (LoRA) | Published results: generalises better *and* steadier | Better on unheard audio, less run-to-run variation |
| **1.5** | Train on before/after pairs (paired consistency) | The organisers' own best technique on this exact data | **The differentiator** — biggest expected gain |
| **1.6** | Rescale scores so 0.5 lands in the right place | A model can rank perfectly and still score badly | Better score, model unchanged |
| **1.7** | Train several times, average the models | Allowed by the rules; stops results bouncing | Same score, much less luck |

⚠️ On 1.5: too much consistency pressure **erases the evidence we need**, so its strength
is tuned, not copied from the paper.

---

## Exp-2 — Does a different wav2vec2 do better?

Same recipe as Exp-1, one string changed. Cheap, and either answer is worth reporting.

| # | Weights | The bet | Status |
|---|---|---|---|
| **2.0** | XLS-R-300M | 436k h, 128 languages incl. Chinese | the Exp-1 default |
| **2.1** | `wav2vec2-large-robust` | Learned from telephone calls — channel-matched | ⚠️ **weakened**: we measured the platforms as wideband, not telephone-band |
| **2.2** | Omnilingual wav2vec 2.0 | Same shape, **10× the training data**, never tested for this task | highest upside, completely unknown |

**Why this is a real experiment, not a formality:** nobody has published any of these three
compared on RTC-transmitted speech. Whichever wins, the comparison is new.

---

## Exp-3 — The novel idea (this is the paper)

Everything in Exp-1 and Exp-2 is already published by someone. **This is not.**

**The problem:** the score is read at a fixed 0.5 cut-off. A detector tuned on clean audio
puts its cut-off in the wrong place once audio is degraded. Published work shows this failing
badly — a detector that is 99.8 % accurate in-domain rejects **78.7 % of genuine speech**
after the shift, and seven known fixes were tested and none worked.

**Our idea:** let the model **predict how degraded its own input is**, and use that prediction
to pick where the cut-off goes. Easy to detect "this is noisy"; hard to detect "this is fake".
So we let the easy judgement steer the hard one.

| # | Step | Purpose |
|---|---|---|
| **3.0** | Plot clean vs noisy score distributions | **Go / no-go.** If they overlap, the idea is a no-op and there is no paper |
| **3.1** | Add a second head that predicts the noise condition | The machinery |
| **3.2** | Use its prediction to pick the cut-off | The method |
| **3.3** | Compare against 5 alternatives incl. an oracle | The paper's main table |
| **3.4** | Sweep the pair-training strength | Shows *when* it starts erasing evidence — the question you asked |

It stays inside the one-model rule: one network, two heads, not two models.

---

**The rule behind all of it:** we proved two systems can score *identically* on clean audio
and then differ by 7.5× once the app's processing is applied. So nothing here is judged on
clean audio.
