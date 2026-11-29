"""Validate the simulator against REAL transmission statistics.

Most teams must guess whether their RTC simulation is faithful. We do not have to:
the dataset ships the same utterance before and after a real platform, so we can apply
our chain to the offline audio and check the result lands where real-online audio lands.

Pass = simulated deltas fall inside the measured p25-p75 band of the real deltas.
"""
import csv, random, sys, warnings
import numpy as np
import soundfile as sf

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rtc_chain import rtc_transmit  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = "/mnt/rtc-sdd/data/rtcfake"
WAV = f"{ROOT}/data/wav"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120


def feats(x, sr=16000):
    if len(x) < sr // 4:
        return None
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    n, hop = 1024, 512
    fr = [x[i:i + n] * np.hanning(n) for i in range(0, max(1, len(x) - n), hop)]
    if not fr:
        return None
    S = np.abs(np.fft.rfft(np.stack(fr), axis=1)).mean(0) + 1e-12
    f = np.fft.rfftfreq(n, 1 / sr)
    tot = S.sum()
    return dict(dur=len(x) / sr, rms=rms,
                hf6=float(S[f > 6000].sum() / tot),
                bw=float(f[S > S.max() * 1e-3].max()),
                crest=float(np.abs(x).max() / rms))


pairs = [(r["offline_id"], r["online_id"])
         for r in csv.DictReader(open(f"{ROOT}/data/meta/train_offline_online_pairs.csv"))
         if r["online_id"]]
random.seed(1)
rng = np.random.default_rng(1)
real_d, sim_d = [], []
for off, on in random.sample(pairs, N):
    a, _ = sf.read(f"{WAV}/{off}", dtype="float32")
    b, _ = sf.read(f"{WAV}/{on}", dtype="float32")
    fa, fb = feats(a), feats(b)
    fs = feats(rtc_transmit(a, rng=rng))
    if not (fa and fb and fs):
        continue
    real_d.append({k: (fb[k] - fa[k]) / abs(fa[k]) * 100 for k in fa})
    sim_d.append({k: (fs[k] - fa[k]) / abs(fa[k]) * 100 for k in fa})

print(f"validated on {len(real_d)} pairs\n")
print(f"{'metric':<16}{'REAL Δ%':>22}{'SIM Δ%':>12}{'':>8}")
print(f"{'':<16}{'p25   median   p75':>22}{'median':>12}{'verdict':>10}")
print("-" * 60)
ok = 0
total = 0
for k, label in [("rms", "RMS level"), ("crest", "crest factor"),
                 ("hf6", "energy >6kHz"), ("bw", "bandwidth"), ("dur", "duration")]:
    r = np.array([d[k] for d in real_d]); s = np.array([d[k] for d in sim_d])
    lo, md, hi = np.percentile(r, [25, 50, 75])
    sm = np.median(s)
    inside = lo <= sm <= hi
    total += 1; ok += inside
    print(f"{label:<16}{lo:>7.1f}{md:>8.1f}{hi:>7.1f}{sm:>12.1f}"
          f"{'  PASS' if inside else '  MISS':>10}")

print(f"\n{ok}/{total} metrics inside the real p25-p75 band")
sys.exit(0 if ok >= 4 else 1)
