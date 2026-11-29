"""Measure what RTC transmission actually does, using the official offline/online pairs.

This is what makes the augmentation simulator faithful instead of guessed: the dataset
ships the SAME utterance before and after passing through a real platform, so the
transformation can be measured directly rather than assumed.

Uses training data only (permitted: train is for training and analysis).
"""
import csv, random, sys, warnings
import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")
ROOT = "/mnt/rtc-sdd/data/rtcfake"
WAV = f"{ROOT}/data/wav"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def feats(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if len(x) < sr // 4:
        return None
    rms = float(np.sqrt(np.mean(x**2)) + 1e-12)
    # magnitude spectrum, averaged over frames
    n = 1024
    hop = 512
    frames = [x[i:i+n] * np.hanning(n) for i in range(0, max(1, len(x)-n), hop)]
    if not frames:
        return None
    S = np.abs(np.fft.rfft(np.stack(frames), axis=1)).mean(0) + 1e-12
    freqs = np.fft.rfftfreq(n, 1/sr)
    tot = S.sum()
    # fraction of energy above 4k and 6k Hz -- where vocoder artifacts and NS act
    hf4 = float(S[freqs > 4000].sum() / tot)
    hf6 = float(S[freqs > 6000].sum() / tot)
    centroid = float((freqs * S).sum() / tot)
    # effective bandwidth: highest freq holding >0.1% of peak
    thr = S.max() * 1e-3
    bw = float(freqs[S > thr].max())
    # crest factor: peak-to-rms, destroyed by AGC/compression
    crest = float(np.abs(x).max() / rms)
    return dict(dur=len(x)/sr, rms=rms, hf4=hf4, hf6=hf6,
                centroid=centroid, bw=bw, crest=crest)


pairs = []
with open(f"{ROOT}/data/meta/train_offline_online_pairs.csv") as f:
    for r in csv.DictReader(f):
        if r["online_id"]:
            pairs.append((r["offline_id"], r["online_id"]))
random.seed(0)
sample = random.sample(pairs, min(N, len(pairs)))
print(f"{len(pairs):,} usable pairs; measuring {len(sample)}\n")

rows = []
for off, on in sample:
    a = feats(f"{WAV}/{off.split('/',1)[1]}".replace("offline", "offline", 1)
              if False else f"{WAV}/{off}")
    b = feats(f"{WAV}/{on}")
    if a and b:
        rows.append((a, b))

print(f"measured {len(rows)} pairs\n")
if not rows:
    sys.exit("no pairs measured -- check paths")

def col(k, side):
    return np.array([r[side][k] for r in rows])

print(f"{'metric':<22}{'offline':>12}{'online':>12}{'change':>14}")
print("-" * 60)
for k, label, fmt in [
    ("dur", "duration (s)", "{:.2f}"),
    ("rms", "RMS level", "{:.4f}"),
    ("crest", "crest factor", "{:.2f}"),
    ("centroid", "spectral centroid Hz", "{:.0f}"),
    ("bw", "bandwidth Hz", "{:.0f}"),
    ("hf4", "energy >4kHz", "{:.4f}"),
    ("hf6", "energy >6kHz", "{:.4f}"),
]:
    o, n_ = np.median(col(k, 0)), np.median(col(k, 1))
    pct = 100 * (n_ - o) / o if o else float("nan")
    print(f"{label:<22}{fmt.format(o):>12}{fmt.format(n_):>12}{pct:>12.1f} %")

d = col("dur", 1) - col("dur", 0)
print(f"\nduration delta: median {np.median(d):+.3f}s  "
      f"p5 {np.percentile(d,5):+.3f}s  p95 {np.percentile(d,95):+.3f}s")
print(f"  -> {100*np.mean(np.abs(d) > 0.05):.1f}% of pairs shift by >50 ms "
      f"(VAD/jitter misalignment)")
hr = col("hf6", 1) / (col("hf6", 0) + 1e-12)
print(f"\nhigh-frequency (>6kHz) energy retained: median {100*np.median(hr):.1f}% "
      f"(p5 {100*np.percentile(hr,5):.1f}%, p95 {100*np.percentile(hr,95):.1f}%)")
print(f"duration distribution (offline): p5 {np.percentile(col('dur',0),5):.1f}s  "
      f"median {np.median(col('dur',0)):.1f}s  p95 {np.percentile(col('dur',0),95):.1f}s")
