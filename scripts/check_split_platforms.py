"""Does the dev split's held-out side contain every RTC platform, in proportion?

RTCFake ships no platform labels, so this infers them. For each offline/online PAIR the
transmission fingerprint is the online clip measured RELATIVE to its own offline original,
which cancels the speech content and leaves what the platform did:

  * per-band log-power change over 24 log-spaced bands, 50 Hz - 7.9 kHz (frequency response)
  * spectral-rolloff ratio (bandwidth kept), level change, crest-factor change
  * change in the share of near-silent frames (VAD / DTX behaviour)

Clusters of those fingerprints stand in for platforms. Because they are a proxy, the
script first checks itself against what the paper says: train has 2 platforms, dev has 3.
  1. sanity  -- dev clusters into 3, and one of dev's 3 clusters is (nearly) absent from
                train. If that fails, the proxy is not separating platforms and the result
                is reported as INCONCLUSIVE, never as a pass.
  2. check   -- each dev cluster's held-out share must sit near the split fraction.

Exit 0 = balanced or inconclusive (reported), 2 = a platform is clearly under/over-held-out.

    python scripts/check_split_platforms.py --jobs 12
"""
from __future__ import annotations
import argparse, csv, json, os
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = "/mnt/rtc-sdd/data/rtcfake/data"
SR = 16000
EDGES = np.geomspace(50, 7900, 25)


def _align(a, b, max_lag=8000):
    n = min(len(a), len(b), SR * 8)
    a, b = a[:n], b[:n]
    c = np.fft.irfft(np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n)))
    c = np.concatenate([c[-max_lag:], c[:max_lag + 1]])
    lag = int(np.argmax(np.abs(c))) - max_lag
    if lag > 0:
        a = a[lag:]
    elif lag < 0:
        b = b[-lag:]
    m = min(len(a), len(b))
    return a[:m], b[:m]


NPERSEG = 1024                                   # 15.6 Hz bins: low bands are narrow
_F = np.fft.rfftfreq(NPERSEG, 1 / SR)
# every band gets at least one bin (the nearest), so no band is ever empty -> NaN
BANDS = [np.where((_F >= lo) & (_F < hi))[0] if np.any((_F >= lo) & (_F < hi))
         else np.array([int(np.argmin(np.abs(_F - (lo + hi) / 2)))])
         for lo, hi in zip(EDGES[:-1], EDGES[1:])]


def _band_db(x):
    f, _, Z = stft(x, fs=SR, nperseg=NPERSEG, noverlap=NPERSEG // 2)
    p = np.abs(Z) ** 2
    out = [10 * np.log10(p[idx].mean() + 1e-12) for idx in BANDS]
    tot = p.sum(0)
    cum = np.cumsum(p.mean(1)); roll = f[np.searchsorted(cum, 0.95 * cum[-1])]
    frame_db = 10 * np.log10(tot + 1e-12)
    silent = float(np.mean(frame_db < frame_db.max() - 45))
    return np.array(out), roll, silent


def fingerprint(job):
    split, off, on = job
    try:
        a, _ = sf.read(f"{ROOT}/wav/{split}/{off}", dtype="float32")
        b, _ = sf.read(f"{ROOT}/wav/{split}/{on}", dtype="float32")
        a = a.mean(1) if a.ndim > 1 else a
        b = b.mean(1) if b.ndim > 1 else b
        a, b = _align(a, b)
        if len(a) < SR:
            return None
        ba, ra, sa = _band_db(a)
        bb, rb, sb = _band_db(b)
        rms = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
        crest = lambda x: 20 * np.log10(np.abs(x).max() / (np.sqrt(np.mean(x ** 2)) + 1e-9) + 1e-9)
        resp = bb - ba
        resp = resp - np.median(resp)                       # shape, not gain
        v = np.concatenate([resp, [rb / max(ra, 1.0), rms(b) - rms(a), crest(b) - crest(a), sb - sa]])
        return (off, v) if np.all(np.isfinite(v)) else None
    except Exception:
        return None


def pairs(split, csv_path=None, limit=0, seed=0):
    rows = [r for r in csv.DictReader(open(csv_path or f"{ROOT}/meta/{split}_offline_online_pairs.csv"))
            if r["online_id"]]
    if limit and len(rows) > limit:
        rows = [rows[i] for i in np.random.default_rng(seed).choice(len(rows), limit, replace=False)]
    return [(split, r["offline_id"].split("/", 1)[1], r["online_id"].split("/", 1)[1]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="/mnt/rtc-sdd/data/dev_split")
    ap.add_argument("--train-sample", type=int, default=4000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--tol", type=float, default=0.08, help="allowed |held-out share - target|")
    a = ap.parse_args()
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    split_info = json.load(open(f"{a.split_dir}/split.json"))
    target = 1 - split_info["frac"]
    held = {l.split()[0] for l in open(f"{a.split_dir}/dev_heldout_label.txt")}
    with Pool(a.jobs) as p:
        dev = [r for r in p.map(fingerprint, pairs("dev"), chunksize=32) if r]
        trn = [r for r in p.map(fingerprint, pairs("train", limit=a.train_sample), chunksize=32) if r]
    print(f"[fp] dev pairs {len(dev):,}  train pairs (sample) {len(trn):,}")
    Xd = np.stack([v for _, v in dev]); Xt = np.stack([v for _, v in trn])
    sc = StandardScaler().fit(np.vstack([Xd, Xt]))
    Xd, Xt = sc.transform(Xd), sc.transform(Xt)

    km = KMeans(3, n_init=20, random_state=0).fit(Xd)
    dl, tl = km.labels_, km.predict(Xt)
    dev_share = np.bincount(dl, minlength=3) / len(dl)
    trn_share = np.bincount(tl, minlength=3) / len(tl)
    # which dev cluster is the platform train lacks: the one with the lowest train/dev ratio
    ratio = trn_share / np.maximum(dev_share, 1e-9)
    novel = int(np.argmin(ratio))
    sanity = ratio[novel] < 0.25 and sorted(ratio)[1] > 0.5
    print("[sanity] cluster  dev-share  train-share  train/dev")
    for k in range(3):
        print(f"           {k}      {dev_share[k]:6.1%}     {trn_share[k]:6.1%}     {ratio[k]:5.2f}"
              + ("   <- absent from train (the 3rd platform)" if k == novel and sanity else ""))

    rep = {"target_heldout_share": target, "sanity_pass": bool(sanity), "clusters": []}
    bad = []
    print(f"[check] held-out share per dev cluster (target {target:.0%} +/- {a.tol:.0%})")
    for k in range(3):
        ids = [u for (u, _), l in zip(dev, dl) if l == k]
        h = sum(u in held for u in ids) / max(1, len(ids))
        ok = abs(h - target) <= a.tol
        bad += [] if ok else [k]
        rep["clusters"].append(dict(cluster=k, n=len(ids), heldout_share=round(h, 4), ok=ok,
                                    novel_platform=bool(k == novel and sanity)))
        print(f"          cluster {k}: {len(ids):5,} pairs, held-out {h:6.1%}  {'ok' if ok else 'OFF'}")
    json.dump(rep, open(f"{a.split_dir}/platform_check.json", "w"), indent=2)
    if not sanity:
        print("VERDICT: INCONCLUSIVE -- fingerprints do not separate train's 2 platforms from "
              "dev's 3, so they are not a reliable platform proxy; the split rests on the "
              "random-assignment argument alone")
        return 0
    if bad:
        print(f"VERDICT: IMBALANCED -- clusters {bad} are off target; re-split with another seed")
        return 2
    print("VERDICT: BALANCED -- every inferred platform, including the one train lacks, is "
          "held out at about the target share")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
