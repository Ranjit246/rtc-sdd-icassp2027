"""Tests for the challenge metric. Run: python harness/test_metric.py"""
import numpy as np
from metric import (macro_f1, challenge_score, expected_calibration_error,
                    best_threshold, remap_to_half, SPOOF, BONAFIDE)

def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    assert cond, name

print("macro_f1")
# perfect separation -> 1.0
y = np.array([SPOOF]*5 + [BONAFIDE]*5)
s = np.array([0.9]*5 + [0.1]*5)
check("perfect -> 1.0", abs(macro_f1(y, s) - 1.0) < 1e-12)
# everything predicted spoof: spoof-F1 = 2*.5*1/1.5 = 0.667, bona-F1 = 0 -> 0.333
check("all-spoof -> 1/3", abs(macro_f1(y, np.ones(10)) - (2/3)/2) < 1e-9)
# threshold is exclusive-below / inclusive-at 0.5
check("score exactly 0.5 counts as spoof",
      macro_f1(np.array([SPOOF]), np.array([0.5])) == 1.0)

print("ranking vs operating point")
# A monotone remap must NOT change ranking, but MUST be able to change macro-F1.
rng = np.random.default_rng(0)
yt = rng.integers(0, 2, 2000)
sc = np.clip(rng.normal(np.where(yt == SPOOF, 0.62, 0.38), 0.18), 0, 1)
before = macro_f1(yt, sc)
t, _ = best_threshold(yt, sc)
after = macro_f1(yt, remap_to_half(sc, t))
# ranking preserved exactly: argsort order must be identical
check("remap preserves ranking",
      np.array_equal(np.argsort(sc, kind="stable"),
                     np.argsort(remap_to_half(sc, t), kind="stable")))
check("remap can improve macro-F1", after >= before - 1e-12)
print(f"      threshold {t:.3f}: macro-F1 {before:.4f} -> {after:.4f}")

print("challenge_score")
cond = np.array(["clean"]*6 + ["noisy"]*4)
yt2 = np.array([SPOOF]*3 + [BONAFIDE]*3 + [SPOOF]*2 + [BONAFIDE]*2)
perfect = np.array([.9]*3 + [.1]*3 + [.9]*2 + [.1]*2)
r = challenge_score(yt2, perfect, cond)
check("perfect -> final 1.0", abs(r["final"] - 1.0) < 1e-12)
check("subset sizes", r["n_clean"] == 6 and r["n_noisy"] == 4)
# noisy must dominate: clean perfect + noisy chance
mixed = np.array([.9]*3 + [.1]*3 + [.9]*2 + [.9]*2)   # noisy all-spoof
r2 = challenge_score(yt2, mixed, cond)
check("0.3/0.7 weighting applied",
      abs(r2["final"] - (0.3*r2["clean"] + 0.7*r2["noisy"])) < 1e-12)
check("noisy failure dominates final", r2["final"] < 0.3*1.0 + 0.7*0.5)
print(f"      clean {r2['clean']:.4f} noisy {r2['noisy']:.4f} final {r2['final']:.4f}")

print("ECE")
check("perfectly calibrated -> ~0",
      expected_calibration_error(np.array([SPOOF]*50+[BONAFIDE]*50),
                                 np.array([1.0]*50+[0.0]*50)) < 1e-9)
check("confidently wrong -> ~1",
      expected_calibration_error(np.array([SPOOF]*50+[BONAFIDE]*50),
                                 np.array([0.0]*50+[1.0]*50)) > 0.99)

print("guards")
try:
    challenge_score(yt2, perfect, np.array(["clean"]*5 + ["quiet"]*5)); ok = False
except ValueError:
    ok = True
check("rejects unknown condition label", ok)

print("\nALL TESTS PASSED")
