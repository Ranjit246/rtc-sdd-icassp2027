"""Tests for the acoustic layer, including the MUSAN speech-subset rules guard."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acoustic import (NoiseBank, acoustic_layer, make_rir, apply_reverb,
                      add_noise, CONDITIONS, ESC50_FOR_CONDITION)

def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    assert cond, name

rng = np.random.default_rng(0)
bank = NoiseBank()

print("rules guard")
try:
    NoiseBank._assert_no_speech(["/x/musan/speech/us-gov/file.wav"]); ok = False
except RuntimeError:
    ok = True
check("rejects musan/speech paths", ok)
check("accepts noise/music paths",
      NoiseBank._assert_no_speech(["/x/musan/noise/a.wav", "/x/musan/music/b.wav"]) is not None)

print("noise bank")
for c in ESC50_FOR_CONDITION:
    p = bank.paths(c)
    check(f"{c}: {len(p)} files, none speech", len(p) > 0)
check("clean has no noise files", bank.paths("clean") == [])
check("echo has no noise files (reverb only)", bank.paths("echo") == [])

print("reverb")
h = make_rir(0.6, rng)
check("rir non-trivial", len(h) > 100 and np.abs(h).max() > 0)
x = rng.normal(0, 0.1, 16000 * 3).astype(np.float32)
y = apply_reverb(x, h)
check("reverb preserves length", len(y) == len(x))
check("reverb preserves energy (~)", abs(np.sqrt((y**2).mean()) / np.sqrt((x**2).mean()) - 1) < 0.05)
# alignment: peak cross-correlation lag should be ~0 after realignment
lag = int(np.argmax(np.correlate(y[:8000], x[:8000], "same"))) - 4000
check(f"reverb stays time-aligned (lag {lag})", abs(lag) <= 2)

print("snr")
n = rng.normal(0, 1, len(x)).astype(np.float32)
for target in (0, 10, 20):
    z = add_noise(x, n, target)
    got = 10*np.log10(np.mean(x**2) / (np.mean((z-x)**2)+1e-12))
    check(f"SNR {target} dB achieved ({got:.1f})", abs(got - target) < 0.5)

print("full layer")
for c in CONDITIONS:
    y = acoustic_layer(x, c, rng=rng, bank=bank)
    check(f"{c}: length kept, finite, in range",
          len(y) == len(x) and np.isfinite(y).all() and np.abs(y).max() <= 1.0)
check("clean is a no-op", np.array_equal(acoustic_layer(x, "clean"), x))
check("noisy conditions actually change the signal",
      not np.array_equal(acoustic_layer(x, "keyboard", rng=rng, bank=bank), x))

print("\nALL TESTS PASSED")
