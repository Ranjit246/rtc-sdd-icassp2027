"""Fidelity measurement: how closely does a simulator match REAL RTC transmission?

This is the capability no other RTC simulator has. TFCL, ADD-C, RADAR and PCL-NET all
build simulators but none can check them, because their datasets have no before/after
pairs. RTCFake ships 37,125 pairs, so we can score a simulator objectively and -- more
usefully -- measure whether adding a stage makes it MORE or LESS faithful.

Fidelity score per axis:
    z = |median(sim delta) - median(real delta)| / IQR(real delta)
so 0 is perfect and 1 means "off by one interquartile range". The overall score is the
mean across axes; lower is better.
"""
from __future__ import annotations
import numpy as np

SR = 16000


def features(x, sr=SR):
    """Signal descriptors spanning level, dynamics, spectrum and time."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < sr // 4:
        return None
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    n, hop = 1024, 512
    idx = range(0, max(1, len(x) - n), hop)
    fr = np.stack([x[i:i + n] * np.hanning(n) for i in idx])
    S = np.abs(np.fft.rfft(fr, axis=1))
    Sm = S.mean(0) + 1e-12
    f = np.fft.rfftfreq(n, 1 / sr)
    tot = Sm.sum()

    def band(lo, hi):
        m = (f >= lo) & (f < hi)
        return float(Sm[m].sum() / tot)

    # spectral flatness: geometric/arithmetic mean -- tonality vs noisiness
    flat = float(np.exp(np.mean(np.log(Sm))) / np.mean(Sm))
    # per-frame energy envelope -> modulation depth, sensitive to AGC/compression
    env = np.sqrt((fr ** 2).mean(1)) + 1e-12
    mod = float(env.std() / env.mean())
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
    return dict(
        dur=len(x) / sr,
        rms=rms,
        crest=float(np.abs(x).max() / rms),
        centroid=float((f * Sm).sum() / tot),
        bw=float(f[Sm > Sm.max() * 1e-3].max()),
        lf=band(0, 1000),
        mf=band(1000, 4000),
        hf4=band(4000, 6000),
        hf6=band(6000, 8000),
        flatness=flat,
        modulation=mod,
        zcr=zcr,
    )


AXES = ["rms", "crest", "centroid", "bw", "lf", "mf", "hf4", "hf6",
        "flatness", "modulation", "zcr", "dur"]


def deltas(before, after):
    """Relative change per axis, in percent."""
    return {k: 100.0 * (after[k] - before[k]) / (abs(before[k]) + 1e-12) for k in AXES}


def fidelity(real_deltas, sim_deltas, axes=None):
    """Compare two delta distributions. Returns per-axis z and the mean."""
    axes = axes or AXES
    out = {}
    for k in axes:
        r = np.array([d[k] for d in real_deltas])
        s = np.array([d[k] for d in sim_deltas])
        iqr = np.percentile(r, 75) - np.percentile(r, 25)
        scale = iqr if iqr > 1e-9 else (np.std(r) + 1e-9)
        out[k] = dict(
            real_median=float(np.median(r)),
            real_p25=float(np.percentile(r, 25)),
            real_p75=float(np.percentile(r, 75)),
            sim_median=float(np.median(s)),
            z=float(abs(np.median(s) - np.median(r)) / scale),
            inside=bool(np.percentile(r, 25) <= np.median(s) <= np.percentile(r, 75)),
        )
    out["_mean_z"] = float(np.mean([out[k]["z"] for k in axes]))
    out["_n_inside"] = int(sum(out[k]["inside"] for k in axes))
    out["_n_axes"] = len(axes)
    return out


def report(fid, title=""):
    if title:
        print(title)
    print(f"{'axis':<12}{'real p25':>10}{'real med':>10}{'real p75':>10}{'sim med':>10}{'z':>8}  ")
    print("-" * 64)
    for k in AXES:
        d = fid[k]
        mark = "ok" if d["inside"] else "  "
        print(f"{k:<12}{d['real_p25']:>10.1f}{d['real_median']:>10.1f}"
              f"{d['real_p75']:>10.1f}{d['sim_median']:>10.1f}{d['z']:>8.2f}  {mark}")
    print(f"\n  mean z = {fid['_mean_z']:.3f}   (lower is better; 0 = exact match)")
    print(f"  inside real IQR on {fid['_n_inside']}/{fid['_n_axes']} axes")
