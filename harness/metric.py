"""Exact RTC-SDD challenge metric, plus calibration diagnostics.

Conventions used throughout this module (stated once, relied on everywhere):

    y_true : int array, 1 = spoof, 0 = bonafide
    y_score: float array in [0, 1], the SPOOF-LIKELIHOOD (higher = more likely spoof)

Note this differs from the official baseline's internal encoding, where class index 0
is spoof and 1 is bonafide and the submitted score is ``softmax(logits)[:, 0]``. That
submitted score is already P(spoof), so it maps directly onto ``y_score`` here.

Official metric (docs/RULES.md section 2):

    Macro-F1 = 0.5 * (F1_spoof + F1_bonafide),  evaluated at a FIXED threshold of 0.5
    final    = lambda * F_clean + (1 - lambda) * F_noisy,   lambda = 0.3

The clean and noisy subsets are scored SEPARATELY and then combined, so the condition
must be supplied explicitly. It is never parsed from the utterance id: progress ids
encode the condition but evaluation ids reportedly do not (FAQ Q12), and deriving any
decision from evaluation metadata violates the data-usage rule. For our own simulated
dev sets we know the condition because we created it.
"""

from __future__ import annotations

import os
import numpy as np

LAMBDA = 0.3
THRESHOLD = 0.5
SPOOF, BONAFIDE = 1, 0


def _f1(y_true: np.ndarray, y_pred: np.ndarray, positive: int) -> float:
    """F1 for one class, treating `positive` as the positive label."""
    tp = int(np.sum((y_pred == positive) & (y_true == positive)))
    fp = int(np.sum((y_pred == positive) & (y_true != positive)))
    fn = int(np.sum((y_pred != positive) & (y_true == positive)))
    if tp == 0:
        # No true positives: F1 is 0 unless the class is absent AND unpredicted,
        # in which case it is conventionally 1 (nothing to get wrong).
        return 1.0 if (fp == 0 and fn == 0) else 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def macro_f1(y_true, y_score, threshold: float = THRESHOLD) -> float:
    """Macro-F1 over {spoof, bonafide} at a fixed threshold. Returns a value in [0, 1]."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score, dtype=float) >= threshold).astype(int)
    return 0.5 * (_f1(y_true, y_pred, SPOOF) + _f1(y_true, y_pred, BONAFIDE))


def challenge_score(y_true, y_score, condition, lam: float = LAMBDA,
                    threshold: float = THRESHOLD) -> dict:
    """The official weighted score.

    condition: array of "clean" / "noisy" per utterance.
    Returns dict with clean, noisy, final (all in [0, 1]) and the subset sizes.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    condition = np.asarray(condition)

    unknown = set(np.unique(condition)) - {"clean", "noisy"}
    if unknown:
        raise ValueError(f"condition must be 'clean' or 'noisy'; got {sorted(unknown)}")

    out = {}
    for name in ("clean", "noisy"):
        m = condition == name
        out[name] = macro_f1(y_true[m], y_score[m], threshold) if m.any() else float("nan")
        out[f"n_{name}"] = int(m.sum())
    out["final"] = lam * out["clean"] + (1 - lam) * out["noisy"]
    return out


def expected_calibration_error(y_true, y_score, n_bins: int = 15) -> float:
    """ECE against the spoof class. Lower is better; 0 means perfectly calibrated."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_score)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y_score > lo) & (y_score <= hi) if lo > 0 else (y_score >= lo) & (y_score <= hi)
        if not m.any():
            continue
        ece += (m.sum() / n) * abs(y_true[m].mean() - y_score[m].mean())
    return float(ece)


def threshold_search() -> str:
    """'uniform' (the original 1/1000 lattice) or 'midpoints' (lattice + score midpoints).

    Read from the THR_SEARCH environment variable at call time, default 'uniform'. It is
    an env var rather than a code change so that a run already in flight keeps the search
    it started with: run_exp1.sh exports it, and every stage of one pipeline (train, dev
    eval) inherits the same value. exp1_mambo3 started before this existed, so its later
    stages see it unset and stay on the uniform lattice end to end.
    """
    v = os.environ.get("THR_SEARCH", "uniform").strip().lower()
    if v not in ("uniform", "midpoints"):
        raise ValueError(f"THR_SEARCH must be 'uniform' or 'midpoints', not {v!r}")
    return v


def threshold_candidates(y_score, grid: int = 999) -> np.ndarray:
    """Thresholds to search: a uniform lattice PLUS the midpoints between adjacent scores.

    A uniform 1/1000 lattice tops out at 0.999. Once a model is confident enough that its
    optimal operating point sits above that -- which is exactly what happened to
    exp1_mambo3 around step 6000 -- the search cannot represent the answer, and the score
    looks like it has stalled when only the measurement has. Midpoints between adjacent
    distinct scores fix that: they enumerate every distinct way of splitting the data, so
    resolution follows the score distribution however compressed it is.

    Only active when THR_SEARCH=midpoints (see `threshold_search`). The uniform lattice
    is kept in the union, so this can never find a worse threshold
    than before. With more distinct scores than `grid`, the midpoints are subsampled
    evenly over RANK, which keeps resolution where the samples actually are.
    """
    y_score = np.asarray(y_score, dtype=float)
    uniform = np.linspace(1 / (grid + 1), grid / (grid + 1), grid)
    if threshold_search() != "midpoints":
        return uniform
    s = np.unique(y_score[np.isfinite(y_score)])
    if s.size < 2:
        return uniform
    mid = (s[:-1] + s[1:]) / 2.0
    if mid.size > grid:
        mid = mid[np.unique(np.linspace(0, mid.size - 1, grid).astype(int))]
    return np.unique(np.concatenate([mid, uniform]))


def best_threshold(y_true, y_score, condition=None, lam: float = LAMBDA,
                   grid: int = 999) -> tuple[float, float]:
    """The threshold maximising the (optionally weighted) objective, and its score.

    This is the operating point we would ship if the metric let us choose one. It does
    not, so instead we remap scores so this point lands at 0.5 -- see `remap_to_half`.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    cands = threshold_candidates(y_score, grid)
    if condition is None:
        scores = [macro_f1(y_true, y_score, t) for t in cands]
    else:
        scores = [challenge_score(y_true, y_score, condition, lam, t)["final"] for t in cands]
    i = int(np.argmax(scores))
    return float(cands[i]), float(scores[i])


def remap_to_half(y_score, t: float) -> np.ndarray:
    """Monotone remap sending threshold `t` to 0.5, preserving order and [0, 1] range.

    The metric reads scores at a fixed 0.5, but we choose what our scores mean: any
    strictly increasing transform is part of the model's output mapping. Ranking is
    unchanged by construction (so EER is unchanged -- see arXiv 2606.21584); only the
    operating point moves, which is the whole point.
    """
    y = np.asarray(y_score, dtype=float)
    t = float(np.clip(t, 1e-6, 1 - 1e-6))
    return np.where(y <= t, 0.5 * y / t, 0.5 + 0.5 * (y - t) / (1 - t))


def read_protocol(path, labelled: bool = True):
    """Read an official protocol. Returns (ids, labels|None). Ids stay opaque strings."""
    ids, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            ids.append(parts[0])
            if labelled:
                if len(parts) < 2:
                    raise ValueError(f"missing label in {path}: {line!r}")
                labels.append(SPOOF if parts[1].lower() in ("spoof", "fake") else BONAFIDE)
    return ids, (np.array(labels) if labelled else None)


def read_scores(path):
    """Read a two-column `id score` submission file into {id: score}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                out[parts[0]] = float(parts[1])
    return out
