"""Score simulator variants against REAL transmission, and test cross-platform transfer.

Two things no other RTC simulator paper can do:

  1. Score a variant objectively (mean z against the real delta distribution).
  2. FIT on one platform set and VALIDATE on another. Training pairs come from 2
     platforms, dev pairs from 3 -- so dev contains a platform the simulator was never
     tuned against. That is a genuine unseen-platform generalisation test for the
     simulator itself, and it is the closest proxy available for the 5 evaluation
     platforms we can never measure.
"""
from __future__ import annotations
import csv, os, random, sys, warnings
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fidelity import features, deltas, fidelity, AXES          # noqa: E402
import rtc_chain as R                                          # noqa: E402

warnings.filterwarnings("ignore")
ROOT = "/mnt/rtc-sdd/data/rtcfake"


def load_pairs(split, n, seed=21):
    wav = f"{ROOT}/data/wav/{split}"
    rows = [r for r in csv.DictReader(open(f"{ROOT}/data/meta/{split}_offline_online_pairs.csv"))
            if r["online_id"]]
    random.seed(seed)
    out = []
    for r in random.sample(rows, min(n, len(rows))):
        try:
            a, _ = sf.read(f"{wav}/{r['offline_id'].split('/', 1)[1]}", dtype="float32")
            b, _ = sf.read(f"{wav}/{r['online_id'].split('/', 1)[1]}", dtype="float32")
        except Exception:
            continue
        fa, fb = features(a), features(b)
        if fa and fb:
            out.append((a, fa, deltas(fa, fb)))
    return out


VARIANTS = {
    "v1 wideband only":        lambda x, rng: R.rtc_transmit(x, rng=rng),
    "v2 + narrowband tail":    lambda x, rng: R.rtc_transmit_v2(x, rng=rng),
    "ablate: no NS":           lambda x, rng: R.rtc_transmit_v2(x, rng=rng, ns=False),
    "ablate: no AGC":          lambda x, rng: R.rtc_transmit_v2(x, rng=rng, agc=False),
    "ablate: no codec":        lambda x, rng: R.rtc_transmit_v2(x, rng=rng, codec=False),
    "ablate: no VAD":          lambda x, rng: R.rtc_transmit_v2(x, rng=rng, vad=False),
    "ablate: no PLC":          lambda x, rng: R.rtc_transmit_v2(x, rng=rng, plc=False),
}


def score(pairs, fn, seed=5):
    rng = np.random.default_rng(seed)
    real, sim = [], []
    for a, fa, dreal in pairs:
        fs = features(fn(a, rng))
        if fs is None:
            continue
        real.append(dreal)
        sim.append(deltas(fa, fs))
    return fidelity(real, sim)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    tr = load_pairs("train", n)
    dv = load_pairs("dev", n)
    print(f"train pairs (2 platforms): {len(tr)}   dev pairs (3 platforms): {len(dv)}\n")
    print(f"{'variant':<24}{'train mean z':>14}{'train in-IQR':>14}"
          f"{'dev mean z':>13}{'dev in-IQR':>12}")
    print("-" * 78)
    for name, fn in VARIANTS.items():
        ft = score(tr, fn)
        fd = score(dv, fn)
        print(f"{name:<24}{ft['_mean_z']:>14.3f}{ft['_n_inside']:>10}/{ft['_n_axes']:<3}"
              f"{fd['_mean_z']:>13.3f}{fd['_n_inside']:>8}/{fd['_n_axes']:<3}", flush=True)
