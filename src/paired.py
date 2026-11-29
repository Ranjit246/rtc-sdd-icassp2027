"""Paired offline/online data and the consistency loss (PCL).

The organisers' own method on this dataset: show the model the same utterance before and
after a real platform and require consistent representations. Reported 7.33 -> 5.81 EER,
and two other groups found the same mechanism independently in 2026 (TFCL, PCL-NET).

ALIGNMENT IS THE HARD PART. We measured that 68 % of real pairs shift by more than 50 ms,
with the 5th percentile at -0.9 s, because transmit-side VAD trims and jitter buffers move
the audio in time. A naive frame-wise MSE would therefore compare misaligned frames for two
thirds of the data. The organisers solved this with phoneme-boundary pooling; we use
cross-correlation alignment, which needs no phoneme recogniser:

  1. estimate the lag between the pair by cross-correlating their energy envelopes
  2. shift the online clip to undo it
  3. compare frame representations, which are then genuinely time-aligned

A frame-level loss is used because the organisers' own ablation shows frame-level features
beat phoneme-level ones (5.81 vs 7.52); phonemes were an alignment device, not the goal.
"""
from __future__ import annotations
import csv, os, sys
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

ROOT = "/mnt/rtc-sdd/data/rtcfake"
WAV = f"{ROOT}/data/wav"
SPOOF, BONAFIDE = 1, 0
_LBL = {"spoof": SPOOF, "fake": SPOOF, "bonafide": BONAFIDE, "real": BONAFIDE}


def estimate_lag(a, b, sr=16000, max_lag_s=1.0, hop=160):
    """Lag in samples that best aligns b to a, via energy-envelope cross-correlation."""
    def env(x):
        n = len(x) // hop
        if n < 4:
            return None
        e = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
        return (e - e.mean()) / (e.std() + 1e-9)
    ea, eb = env(a), env(b)
    if ea is None or eb is None:
        return 0
    max_lag = int(max_lag_s * sr / hop)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n], eb[:n]
    corr = np.correlate(ea, eb, mode="full")
    centre = len(eb) - 1
    lo, hi = max(0, centre - max_lag), min(len(corr), centre + max_lag + 1)
    best = int(np.argmax(corr[lo:hi])) + lo
    return (best - centre) * hop


class PairedDataset(Dataset):
    """Yields (offline, online, label) for utterances that have a real transmitted partner."""

    def __init__(self, split="train", cut=64600, align=True, seed=0, limit=0, pairs_csv=None):
        """pairs_csv: use this pairs file instead of the split's full one (same format) --
        e.g. only the dev-train pairs of a dev split, so no held-out utterance is seen."""
        labels = {}
        with open(f"{ROOT}/data/{split}_label.txt", encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 2:
                    labels[p[0]] = _LBL[p[1].lower()]
        self.pairs = []
        with open(pairs_csv or f"{ROOT}/data/meta/{split}_offline_online_pairs.csv") as f:
            for r in csv.DictReader(f):
                if not r["online_id"]:
                    continue                      # 1,535 train items have no partner
                off = r["offline_id"].split("/", 1)[1]
                on = r["online_id"].split("/", 1)[1]
                if off in labels:
                    self.pairs.append((off, on, labels[off]))
        if limit:
            self.pairs = self.pairs[:limit]
        self.base = f"{WAV}/{split}"
        self.cut, self.align, self.seed = cut, align, seed

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        off, on, y = self.pairs[i]
        a, _ = sf.read(f"{self.base}/{off}", dtype="float32")
        b, _ = sf.read(f"{self.base}/{on}", dtype="float32")
        if a.ndim > 1:
            a = a.mean(1)
        if b.ndim > 1:
            b = b.mean(1)
        if self.align:
            lag = estimate_lag(a, b)
            if lag > 0:
                b = np.pad(b, (lag, 0))[:len(b)]
            elif lag < 0:
                b = np.concatenate([b[-lag:], np.zeros(-lag, dtype=np.float32)])
        # same crop window for both, so frames correspond after alignment
        n = min(len(a), len(b))
        if n >= self.cut:
            s = 0
            a, b = a[s:s + self.cut], b[s:s + self.cut]
        else:
            reps = int(self.cut / max(n, 1)) + 1
            a = np.tile(a[:n], reps)[:self.cut]
            b = np.tile(b[:n], reps)[:self.cut]
        return (torch.from_numpy(np.ascontiguousarray(a)),
                torch.from_numpy(np.ascontiguousarray(b)), y)


def consistency_loss(feat_a, feat_b, kind="cosine"):
    """Pull paired representations together. feat_*: (B, T, D) or (B, D)."""
    if feat_a.ndim == 3:
        feat_a = feat_a.mean(1)
        feat_b = feat_b.mean(1)
    if kind == "mse":
        return torch.nn.functional.mse_loss(feat_a, feat_b)
    # cosine is scale-invariant, so it does not fight the AGC-driven level change we
    # measured (+82 % RMS) -- it asks for the same direction, not the same magnitude.
    return (1.0 - torch.nn.functional.cosine_similarity(feat_a, feat_b, dim=-1)).mean()


# ---------------------------------------------------------------------------------
# TFCL-style pairs: clean vs OUR SIMULATED degradation, rather than real offline/online.
#
# The organisers' own ablation (arXiv 2607.17761, same lab as the challenge) shows that
# training on a mix of clean and degraded audio WITHOUT a consistency term does not help
# -- noisy EER 6.31 (clean-only) -> 6.95 (naive mix) -- while the same data WITH the
# consistency term gives 3.87. That is exactly the pattern our Exp-1.1 showed: the
# clean/noisy gap narrowed but the headline barely moved.
#
# Crucially this pairs an utterance with a degraded copy of ITSELF, so the two views are
# perfectly aligned by construction -- no cross-correlation needed, unlike the real
# offline/online pairs where 68 % shift by >50 ms.
# ---------------------------------------------------------------------------------
class SimulatedPairDataset(Dataset):
    """Yields (clean, simulated-degraded, label) for the same utterance."""

    def __init__(self, protocol, split="train", cut=64600, seed=0, limit=0):
        self.items = []
        with open(protocol, encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 2:
                    self.items.append((p[0], _LBL[p[1].lower()]))
        if limit:
            self.items = self.items[:limit]
        self.base = f"{WAV}/{split}"
        self.cut, self.seed = cut, seed
        self._sim = None
        self._bank = None

    def __len__(self):
        return len(self.items)

    def _degrade(self, x, rng):
        if self._sim is None:
            import os as _os, sys as _sys
            base = _os.path.join(_os.path.dirname(_os.path.dirname(
                _os.path.abspath(__file__))), "augment")
            if base not in _sys.path:
                _sys.path.insert(0, base)
            from pipeline import simulate, NOISY_CONDITIONS
            from acoustic import NoiseBank
            self._sim = (simulate, NOISY_CONDITIONS)
            self._bank = NoiseBank()
        simulate, conds = self._sim
        c = conds[int(rng.integers(len(conds)))]
        try:
            return simulate(x, c, rng=rng, bank=self._bank).astype(np.float32)
        except Exception:
            return x

    def __getitem__(self, i):
        uid, y = self.items[i]
        x, _ = sf.read(f"{self.base}/{uid}", dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        rng = np.random.default_rng(self.seed * 7_919 + i)
        n = len(x)
        if n >= self.cut:
            s = int(rng.integers(0, n - self.cut + 1))
            x = x[s:s + self.cut]
        else:
            x = np.tile(x, int(self.cut / max(n, 1)) + 1)[:self.cut]
        d = self._degrade(x, rng)
        if len(d) != self.cut:
            d = (d[:self.cut] if len(d) > self.cut
                 else np.pad(d, (0, self.cut - len(d))))
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(d.astype(np.float32))), y)


def cka_loss(a, b):
    """1 - linear CKA between two feature sets. TFCL's frequency term.

    Second-order structural similarity rather than point-wise matching: it does not demand
    the two views be numerically identical, only that their internal geometry agrees.

    Computed via the SAMPLE-space Gram matrices (B x B), not the feature-space ones. The
    feature dimension here is T*D ~ 2e5, so the feature-space form would need a 2e5 x 2e5
    matrix -- about 170 GB. The Gram form is mathematically identical and B x B.
    """
    if a.ndim == 3:                       # (B, T, D) -> (B, D), pooled over time
        a, b = a.mean(1), b.mean(1)
    a = a.float()
    b = b.float()
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    K = a @ a.T                           # (B, B)
    L = b @ b.T
    n = K.shape[0]
    H = torch.eye(n, device=K.device, dtype=K.dtype) - 1.0 / n
    Kc, Lc = H @ K @ H, H @ L @ H
    hsic = (Kc * Lc).sum()
    denom = torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum() + 1e-12)
    return 1.0 - hsic / (denom + 1e-8)
