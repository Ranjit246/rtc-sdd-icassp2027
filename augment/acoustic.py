"""Acoustic layer: what the microphone captures BEFORE the platform touches it.

Order is load-bearing. The dataset was built as:
    speech -> environmental noise added -> RTC transmission
so this module runs before `rtc_chain.rtc_transmit`. Getting it backwards means the
platform's noise suppressor never sees the noise, which is precisely the interaction
that destroys detectors.

The six evaluation noise conditions are NAMED by the organisers -- echo, keyboard,
footsteps, rain, office, coffee shop -- so this is a matched simulator, not generic
augmentation.

RULES: external augmentation data must be non-speech (FAQ Q7). ESC-50 is environmental
sound only. MUSAN is filtered to noise/ and music/ -- `musan/speech/` is BANNED and the
loader asserts it is never touched, because the stock Kaldi/ESPnet/SpeechBrain recipes
include it by default. Reverberation is generated procedurally with pyroomacoustics,
so it introduces no external data at all.
"""

from __future__ import annotations

import glob
import os
import numpy as np

SR = 16000
NOISE_ROOT = "/mnt/rtc-sdd/data/noise"

# ESC-50 class names matching the named evaluation conditions.
ESC50_FOR_CONDITION = {
    "keyboard":  ["keyboard_typing", "mouse_click"],
    "footsteps": ["footsteps"],
    "rain":      ["rain"],
    "office":    ["clock_tick", "clock_alarm", "can_opening", "door_wood_knock"],
    "coffee":    ["pouring_water", "drinking_sipping", "washing_machine", "vacuum_cleaner"],
}
CONDITIONS = ["clean", "office", "coffee", "echo", "rain", "footsteps", "keyboard"]


class NoiseBank:
    """Lazily indexes non-speech noise files, with the MUSAN speech ban enforced."""

    def __init__(self, root: str = NOISE_ROOT):
        self.root = root
        self._cache: dict[str, list[str]] = {}
        self._esc_meta = None

    # -- rules guard ------------------------------------------------------------
    @staticmethod
    def _assert_no_speech(paths):
        bad = [p for p in paths if os.sep + "speech" + os.sep in p]
        if bad:
            raise RuntimeError(
                f"RULES VIOLATION: {len(bad)} speech file(s) in the noise bank, e.g. {bad[0]}. "
                "External augmentation data must be non-speech (FAQ Q7)."
            )
        return paths

    def _esc_paths(self, classes):
        if self._esc_meta is None:
            import csv
            meta = f"{self.root}/ESC-50-master/meta/esc50.csv"
            if not os.path.exists(meta):
                self._esc_meta = {}
            else:
                d = {}
                for r in csv.DictReader(open(meta)):
                    d.setdefault(r["category"], []).append(
                        f"{self.root}/ESC-50-master/audio/{r['filename']}")
                self._esc_meta = d
        out = []
        for c in classes:
            out += self._esc_meta.get(c, [])
        return out

    def _musan_noise(self):
        pats = [f"{self.root}/musan/noise/**/*.wav", f"{self.root}/musan/music/**/*.wav"]
        out = []
        for p in pats:
            out += glob.glob(p, recursive=True)
        return out

    def paths(self, condition: str) -> list[str]:
        if condition in self._cache:
            return self._cache[condition]
        if condition in ("clean", "echo"):
            p = []                                  # echo is reverb-only, no additive noise
        elif condition in ESC50_FOR_CONDITION:
            p = self._esc_paths(ESC50_FOR_CONDITION[condition])
            if condition in ("office", "coffee"):
                p = p + self._musan_noise()         # broaden ambient conditions
        else:
            raise ValueError(f"unknown condition {condition!r}; expected {CONDITIONS}")
        self._cache[condition] = self._assert_no_speech(p)
        return self._cache[condition]

    def sample(self, condition, n_samples, rng):
        import soundfile as sf
        paths = self.paths(condition)
        if not paths:
            return None
        buf = np.zeros(n_samples, dtype=np.float32)
        filled = 0
        while filled < n_samples:
            p = paths[int(rng.integers(len(paths)))]
            try:
                y, sr = sf.read(p, dtype="float32")
            except Exception:
                continue
            if y.ndim > 1:
                y = y.mean(1)
            if sr != SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            take = min(len(y), n_samples - filled)
            buf[filled:filled + take] = y[:take]
            filled += take
        return buf


# ------------------------------------------------------------------ reverberation
def make_rir(rt60: float, rng, sr: int = SR) -> np.ndarray:
    """Procedural room impulse response -- no external data, so no rules exposure.

    pyroomacoustics image-source method, the same approach TFCL used for echo.
    """
    import pyroomacoustics as pra

    dims = np.array([rng.uniform(3, 8), rng.uniform(3, 8), rng.uniform(2.4, 3.5)])
    try:
        absorption, max_order = pra.inverse_sabine(rt60, dims)
    except ValueError:
        absorption, max_order = 0.4, 6
    max_order = int(min(max_order, 12))
    room = pra.ShoeBox(dims, fs=sr, max_order=max_order,
                       materials=pra.Material(absorption))
    src = dims * np.array([rng.uniform(.2, .8), rng.uniform(.2, .8), rng.uniform(.4, .7)])
    mic = dims * np.array([rng.uniform(.2, .8), rng.uniform(.2, .8), rng.uniform(.4, .7)])
    room.add_source(src)
    room.add_microphone(mic.reshape(3, 1))
    room.compute_rir()
    h = np.asarray(room.rir[0][0], dtype=np.float32)
    return h / (np.abs(h).max() + 1e-9)


def apply_reverb(x, rir):
    """Convolve, then re-align on the RIR peak and rescale energy.

    The realignment matters: without it the reverberant signal is delayed relative to the
    original, which breaks any frame-aligned paired loss. XEUS's authors call this step
    'crucial' for the same reason.
    """
    y = np.convolve(x, rir)[:len(x) + len(rir) - 1]
    peak = int(np.argmax(np.abs(rir)))
    y = y[peak:peak + len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    e0 = np.sqrt(np.mean(x ** 2)) + 1e-12
    e1 = np.sqrt(np.mean(y ** 2)) + 1e-12
    return (y * (e0 / e1)).astype(np.float32)


# --------------------------------------------------------------------- full layer
def add_noise(x, noise, snr_db):
    if noise is None:
        return x
    ex = np.mean(x ** 2) + 1e-12
    en = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(ex / (en * 10 ** (snr_db / 10)))
    return (x + noise * scale).astype(np.float32)


_BANK = None


def acoustic_layer(x, condition="clean", rng=None, snr_db=None,
                   rt60=None, bank=None):
    """Apply one named evaluation condition to clean speech.

    conditions: clean, office, coffee, echo, rain, footsteps, keyboard
    """
    global _BANK
    rng = rng or np.random.default_rng()
    if condition == "clean":
        return np.asarray(x, dtype=np.float32)
    y = np.asarray(x, dtype=np.float32)

    # echo = reverberation; every other condition gets a light room too, because a
    # microphone in a real room is never anechoic.
    if condition == "echo":
        rt = rt60 if rt60 is not None else float(rng.uniform(0.4, 0.9))
        y = apply_reverb(y, make_rir(rt, rng))
    else:
        if rng.random() < 0.5:
            y = apply_reverb(y, make_rir(float(rng.uniform(0.15, 0.35)), rng))
        if bank is None:
            if _BANK is None:
                _BANK = NoiseBank()
            bank = _BANK
        n = bank.sample(condition, len(y), rng)
        snr = snr_db if snr_db is not None else float(rng.uniform(5, 20))
        y = add_noise(y, n, snr)

    m = np.abs(y).max()
    return (y / m * 0.99).astype(np.float32) if m > 1.0 else y
