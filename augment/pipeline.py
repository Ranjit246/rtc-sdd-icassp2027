"""The full augmentation pipeline: acoustic layer, then RTC chain.

    clean speech
      -> ACOUSTIC LAYER   reverb + named environmental noise   (acoustic.py)
      -> RTC CHAIN        NS, AGC/DRC, Opus, packet loss, VAD  (rtc_chain.py)

The order is the one the dataset was built with, and it is the whole point: the
platform's noise suppressor must see the environmental noise, because that interaction
is what destroys the spoofing cues. Reversing it produces audio that looks degraded but
has the wrong artifact structure.
"""
from __future__ import annotations
import numpy as np
from acoustic import acoustic_layer, CONDITIONS, NoiseBank
from rtc_chain import rtc_transmit

# Evaluation noise conditions. "clean" is still TRANSMITTED -- it just has no
# environmental noise added, matching the challenge's clean-online subset.
NOISY_CONDITIONS = [c for c in CONDITIONS if c != "clean"]


def simulate(x, condition="clean", rng=None, bank=None, rtc_opts=None):
    """Clean speech -> simulated post-transmission audio under `condition`."""
    rng = rng or np.random.default_rng()
    y = acoustic_layer(x, condition, rng=rng, bank=bank)
    return rtc_transmit(y, rng=rng, **(rtc_opts or {}))


def simulate_batch(xs, rng=None, bank=None, conditions=None, rtc_opts=None):
    """Assign each item a random condition; returns (audio list, condition list)."""
    rng = rng or np.random.default_rng()
    pool = conditions or NOISY_CONDITIONS
    out, cond = [], []
    for x in xs:
        c = pool[int(rng.integers(len(pool)))]
        out.append(simulate(x, c, rng=rng, bank=bank, rtc_opts=rtc_opts))
        cond.append(c)
    return out, cond
