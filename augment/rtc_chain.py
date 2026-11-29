"""Simulated RTC transmission chain, fitted to measurements of the real pairs.

Targets come from docs/RTC_MEASUREMENT.md (400 real offline/online training pairs):

    RMS level            +82 %
    crest factor         -13 %
    energy >6 kHz        -30 %   (median 71 % retained)
    bandwidth             -1.3 % (WIDEBAND -- do NOT downsample to 8 kHz)
    duration              -4 %,  >50 ms shift on 68 % of items

Order matters and matches how the dataset was built: environmental noise is captured
acoustically FIRST, then the platform processes the already-noisy signal. The acoustic
layer therefore lives in `acoustic.py` and runs before this chain.

Every stage is independently switchable so the paper's ablation table falls out of the
implementation. Rules note: no stage uses external SPEECH data; local simulation of
RTC processing is explicitly permitted (FAQ Q5).
"""

from __future__ import annotations

import io
import numpy as np

SR = 16000


# --------------------------------------------------------------------------- utils
def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def _stft(x, n=512, hop=128):
    w = np.hanning(n).astype(np.float32)
    pad = (-(len(x) - n) % hop) % hop
    xp = np.pad(x, (0, pad + n))
    idx = np.arange(0, len(xp) - n + 1, hop)
    frames = np.stack([xp[i:i + n] * w for i in idx])
    return np.fft.rfft(frames, axis=1), len(x)


def _istft(S, length, n=512, hop=128):
    w = np.hanning(n).astype(np.float32)
    frames = np.fft.irfft(S, n=n, axis=1) * w
    out = np.zeros(len(frames) * hop + n, dtype=np.float64)
    norm = np.zeros_like(out)
    for i, f in enumerate(frames):
        out[i * hop:i * hop + n] += f
        norm[i * hop:i * hop + n] += w ** 2
    out /= np.maximum(norm, 1e-8)
    return out[:length].astype(np.float32)


# --------------------------------------------------------------------- 1. noise sup.
def noise_suppression(x, strength=1.0, rng=None):
    """Spectral-gating NS that attenuates low-SNR bins, biased toward high frequencies.

    Platforms denoise aggressively, which is what strips the >6 kHz band where vocoder
    artifacts live. Tuned so default strength retains ~70 % of >6 kHz energy.
    """
    rng = rng or np.random.default_rng()
    S, L = _stft(x)
    mag, phase = np.abs(S), np.angle(S)
    # per-bin noise floor from the quietest 10% of frames
    floor = np.quantile(mag, 0.10, axis=0, keepdims=True)
    snr = mag / (floor + 1e-9)
    gain = snr ** 2 / (0.25 + snr ** 2)                     # Wiener-like, gentle
    freqs = np.fft.rfftfreq(512, 1 / SR)
    # extra attenuation above 4 kHz, ramping in -- this is the artifact-stripping part
    hf = np.clip((freqs - 4000.0) / 4000.0, 0.0, 1.0)[None, :]
    gain = gain * (1.0 - 0.05 * strength * hf)
    gain = np.clip(gain, 0.05, 1.0)
    return _istft(mag * gain * np.exp(1j * phase), L)


# ------------------------------------------------------------------------ 2. AGC/DRC
def agc_drc(x, target_rms=0.135, ratio=1.5, knee_db=10.0, rng=None):
    """Automatic gain control + soft-knee compression.

    The largest measured effect: RMS +82 %, crest factor -13 %. Compress first (flattens
    peaks), then normalise to the measured online level.
    """
    rng = rng or np.random.default_rng()
    thr = 0.60 * np.abs(x).max() if np.abs(x).max() > 0 else 1.0
    a = np.abs(x) + 1e-12
    over_db = 20 * np.log10(a / thr)
    # soft knee
    comp_db = np.where(
        over_db <= -knee_db / 2, 0.0,
        np.where(over_db >= knee_db / 2,
                 over_db * (1 / ratio - 1),
                 ((1 / ratio - 1) * (over_db + knee_db / 2) ** 2) / (2 * knee_db)))
    y = np.sign(x) * a * (10 ** (comp_db / 20))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def normalise_level(x, target_rms=0.135, rng=None):
    """Receive-side level normalisation -- applied LAST so later stages cannot undo it.

    Measured target: online median RMS 0.135, i.e. ~+82 % over offline.
    """
    rng = rng or np.random.default_rng()
    tgt = target_rms * float(rng.uniform(0.88, 1.12))
    y = x * (tgt / _rms(x))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# -------------------------------------------------------------------------- 3. codec
FFMPEG = "/mnt/rtc-sdd/envs/sdd/bin/ffmpeg"


def opus_codec(x, bitrate=24000, cutoff=20000, application="voip",
               packet_loss_pct=0, fec=False, frame_ms=20):
    """Encode/decode through libopus via ffmpeg. WIDEBAND -- no 8 kHz downsampling.

    Shells out to ffmpeg rather than using PyAV because PyAV silently ignored the
    encoder options: `cutoff=6000` and `cutoff=20000` produced identical output, and
    the codec was stripping ~91 % of the >6 kHz band on HF-rich material against a
    measured target of ~30 %. Measured bandwidth loss in the real data is only 1.3 %,
    so the narrowband behaviour was simply wrong.

    `packet_loss_pct` + `fec` let libopus do its own loss concealment, which is more
    faithful than dropping frames by hand.
    """
    import subprocess

    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1, 1) * 32767).astype("<i2").tobytes()
    enc = [FFMPEG, "-hide_banner", "-loglevel", "error",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
           "-c:a", "libopus", "-b:a", str(int(bitrate)),
           "-application", str(application), "-cutoff", str(int(cutoff)),
           "-frame_duration", str(frame_ms), "-vbr", "on"]
    if packet_loss_pct:
        enc += ["-packet_loss", str(int(packet_loss_pct))]
        if fec:
            enc += ["-fec", "1"]
    enc += ["-f", "ogg", "pipe:1"]
    ogg = subprocess.run(enc, input=pcm, capture_output=True).stdout
    if not ogg:
        return np.asarray(x, dtype=np.float32)

    dec = [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"]
    raw = subprocess.run(dec, input=ogg, capture_output=True).stdout
    if not raw:
        return np.asarray(x, dtype=np.float32)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


# ------------------------------------------------------------- 4. packet loss + PLC
def packet_loss(x, loss_rate=0.03, frame_ms=20, rng=None):
    """Drop packets and conceal by fading the previous frame -- what a jitter buffer does."""
    rng = rng or np.random.default_rng()
    n = int(SR * frame_ms / 1000)
    y = x.copy()
    for i in range(0, len(y) - n, n):
        if rng.random() < loss_rate:
            prev = y[max(0, i - n):i]
            if len(prev) == n:
                y[i:i + n] = prev * np.linspace(0.7, 0.0, n)   # fade-out concealment
            else:
                y[i:i + n] = 0.0
    return y


# ----------------------------------------------------------------- 5. VAD-style trim
def vad_trim(x, rng=None, thresh_db=-45.0):
    """Trim leading/trailing low-energy regions, as a transmit-side VAD would.

    Measured: 68 % of real pairs shift by >50 ms; p5 is -0.9 s. This stage is what makes
    paired frames misaligned, which is why the consistency loss needs an alignment device.
    """
    rng = rng or np.random.default_rng()
    n, hop = 400, 160
    if len(x) < n:
        return x
    idx = np.arange(0, len(x) - n, hop)
    e = np.array([20 * np.log10(_rms(x[i:i + n])) for i in idx])
    peak = e.max()
    keep = np.where(e > min(thresh_db, peak - 35))[0]
    if len(keep) == 0:
        return x
    s = int(idx[keep[0]])
    t = int(min(len(x), idx[keep[-1]] + n))
    # jitter the boundaries a little so the shift distribution is not degenerate
    s = max(0, s + int(rng.normal(0, 0.02 * SR)))
    t = min(len(x), t + int(rng.normal(0, 0.02 * SR)))
    return x[s:t] if t > s + SR // 10 else x


# ------------------------------------------------------------------------ full chain
# plc defaults to FALSE on measured evidence. Packet-loss simulation made the chain
# LESS faithful: dev-pair mean z went 0.192 (off) -> 0.255 (0-1.5 %) -> 0.281 (0-3 %) ->
# 0.345 (0-6 %), monotonically worse. RTCFake was recorded over a local two-PC rig with
# a virtual audio device, so the real audio carries no packet-loss signature, and adding
# one injects damage the evaluation data does not contain. Every other RTC simulator
# (TFCL, ADD-C, RADAR) includes packet loss; none could check whether it belonged.
# The stage is kept for robustness experiments -- pass plc=True to enable.
DEFAULT = dict(ns=True, agc=True, codec=True, plc=False, vad=True,
               ns_strength=1.0, bitrate=(40000, 64000), loss_rate=(0.0, 0.03))


def rtc_transmit(x, rng=None, **opts):
    """Run the full chain. Pass ns=False etc. to ablate a stage."""
    rng = rng or np.random.default_rng()
    o = {**DEFAULT, **opts}
    y = np.asarray(x, dtype=np.float32)
    if o["ns"]:
        y = noise_suppression(y, o["ns_strength"], rng)
    if o["agc"]:
        y = agc_drc(y, rng=rng)
    if o["codec"]:
        lo, hi = o["bitrate"] if isinstance(o["bitrate"], tuple) else (o["bitrate"],) * 2
        y = opus_codec(y, int(rng.integers(lo, hi + 1)))
    if o["plc"]:
        lo, hi = o["loss_rate"] if isinstance(o["loss_rate"], tuple) else (o["loss_rate"],) * 2
        y = packet_loss(y, float(rng.uniform(lo, hi)), rng=rng)
    if o["vad"]:
        y = vad_trim(y, rng)
    if o["agc"]:
        y = normalise_level(y, rng=rng)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# =============================================================================
# Extended stages -- the union of what TFCL / ADD-C / RADAR / PCL-NET simulate,
# plus VoIP behaviours none of them model. Every stage is optional and its value
# is decided by MEASUREMENT (augment/ablate_stages.py), not by assumption.
# =============================================================================

def aec_residue(x, rng=None, erle_db=None, nonlinear=0.3):
    """Residual echo after acoustic echo cancellation.

    TFCL simulates AEC; we did not. Real AEC never cancels perfectly: it leaves a
    delayed, attenuated copy (set by ERLE, echo return loss enhancement) plus nonlinear
    distortion from the loudspeaker it could not model.
    """
    rng = rng or np.random.default_rng()
    erle = erle_db if erle_db is not None else float(rng.uniform(18, 35))
    delay = int(rng.uniform(0.02, 0.12) * SR)
    g = 10 ** (-erle / 20)
    y = x.copy()
    if delay < len(x):
        echo = np.zeros_like(x)
        echo[delay:] = x[:-delay] * g
        # loudspeaker nonlinearity the canceller cannot model
        echo = echo + nonlinear * g * np.tanh(3.0 * echo)
        y = y + echo
    return y.astype(np.float32)


def rnnoise(x, model_path=None):
    """Real RNNoise suppression via ffmpeg's `arnndn`, if a model file is present.

    RNNoise is what RTC stacks actually run, and RTCFake's own office/coffee noise came
    from the RNNoise corpus. Falls back to the spectral gate when no model is available.
    """
    import os
    import subprocess
    if not model_path or not os.path.exists(model_path):
        return None
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
           "-af", f"arnndn=m={model_path}",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"]
    raw = subprocess.run(cmd, input=pcm, capture_output=True).stdout
    if not raw:
        return None
    y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


CODECS = {
    # name: (ffmpeg encoder, bitrate range, extra args, container)
    "opus":  ("libopus", (24000, 64000), ["-application", "voip", "-cutoff", "20000"], "ogg"),
    "g722":  ("g722",    (64000, 64000), [], "wav"),
    "g726":  ("g726",    (16000, 40000), [], "wav"),
    "aac":   ("aac",     (32000, 96000), [], "adts"),
}


def codec_roundtrip(x, name="opus", rng=None, bitrate=None, dtx=False):
    """Encode/decode through one of several real codecs.

    ADD-C uses six codecs; we used only Opus. The seven evaluation platforms do not all
    use the same codec, so variety here is a closer match to the unseen-platform axis.
    """
    import subprocess
    rng = rng or np.random.default_rng()
    enc_name, (lo, hi), extra, container = CODECS[name]
    br = int(bitrate if bitrate else rng.integers(lo, hi + 1))
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    enc = [FFMPEG, "-hide_banner", "-loglevel", "error",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
           "-c:a", enc_name, "-b:a", str(br)] + list(extra)
    if dtx and enc_name == "libopus":
        enc += ["-dtx", "1"]
    enc += ["-f", container, "pipe:1"]
    blob = subprocess.run(enc, input=pcm, capture_output=True).stdout
    if not blob:
        return np.asarray(x, dtype=np.float32)
    dec = [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"]
    raw = subprocess.run(dec, input=blob, capture_output=True).stdout
    if not raw:
        return np.asarray(x, dtype=np.float32)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def jitter_warp(x, rng=None, max_pct=0.02):
    """Small time-base drift from jitter-buffer adaptation.

    Nobody models this. A jitter buffer that grows or shrinks resamples the stream
    slightly, which is a plausible contributor to the timing shifts we measured on
    68 % of real pairs.
    """
    rng = rng or np.random.default_rng()
    f = 1.0 + float(rng.uniform(-max_pct, max_pct))
    n = max(1, int(len(x) / f))
    idx = np.linspace(0, len(x) - 1, n)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def loudness_normalise(x, target_lufs=-20.0):
    """EBU R128 loudness normalisation, as RADAR applies and real endpoints do.

    More principled than RMS scaling because it is perceptually weighted.
    """
    import subprocess
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
           "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"]
    raw = subprocess.run(cmd, input=pcm, capture_output=True).stdout
    if not raw:
        return np.asarray(x, dtype=np.float32)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def resample_roundtrip(x, via=48000):
    """16 kHz -> 48 kHz -> 16 kHz, the conversion Opus performs internally.

    Cheap, and it introduces the filter ripple a real endpoint would.
    """
    import librosa
    up = librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=SR, target_sr=via)
    return librosa.resample(up, orig_sr=via, target_sr=SR)[:len(x)].astype(np.float32)


EXTENDED = dict(aec=False, rnnoise_model=None, codec_name="opus", dtx=False,
                jitter=False, loudnorm=False, resample=False)


def rtc_transmit_ext(x, rng=None, **opts):
    """Extended chain. Stage order follows a real endpoint: capture -> AEC -> NS ->
    AGC -> encode -> network -> decode -> jitter -> VAD -> output levelling."""
    rng = rng or np.random.default_rng()
    o = {**DEFAULT, **EXTENDED, **opts}
    y = np.asarray(x, dtype=np.float32)
    if o["aec"]:
        y = aec_residue(y, rng)
    if o["ns"]:
        r = rnnoise(y, o["rnnoise_model"]) if o["rnnoise_model"] else None
        y = r if r is not None else noise_suppression(y, o["ns_strength"], rng)
    if o["agc"]:
        y = agc_drc(y, rng=rng)
    if o["resample"]:
        y = resample_roundtrip(y)
    if o["codec"]:
        y = codec_roundtrip(y, o["codec_name"], rng, dtx=o["dtx"])
    if o["plc"]:
        lo, hi = o["loss_rate"] if isinstance(o["loss_rate"], tuple) else (o["loss_rate"],) * 2
        y = packet_loss(y, float(rng.uniform(lo, hi)), rng=rng)
    if o["jitter"]:
        y = jitter_warp(y, rng)
    if o["vad"]:
        y = vad_trim(y, rng)
    if o["loudnorm"]:
        y = loudness_normalise(y)
    elif o["agc"]:
        y = normalise_level(y, rng=rng)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- narrowband tail
# Measured on real pairs: bandwidth delta is -1.8 % at the median but -10.4 % at p5 and
# -35.6 % at the minimum. Most transmission is wideband, but a real minority narrows
# sharply -- a telephony-style condition our chain produced 0 % of the time. Unseen
# evaluation platforms (P04-P07) are more likely to sit in that tail than P01-P02 are,
# so covering it matters for the unseen-platform axis.
NARROWBAND_CODECS = {
    "g722":   ("g722", 64000, [], "wav"),            # 7 kHz wideband telephony
    "mulaw":  ("pcm_mulaw", None, [], "wav"),        # G.711 mu-law, 3.4 kHz
    "alaw":   ("pcm_alaw", None, [], "wav"),         # G.711 A-law, 3.4 kHz
    "g726":   ("g726", 32000, [], "wav"),            # ADPCM, 3.4 kHz
}


def narrowband(x, kind="mulaw", rng=None, resample_to=8000):
    """Telephony-style narrowband round trip: downsample, codec, upsample.

    Unlike the wideband path this DOES resample to 8 kHz, because that is what a
    narrowband endpoint genuinely does. It is applied to a minority of items, at the
    rate the real distribution shows.
    """
    import subprocess
    import librosa
    rng = rng or np.random.default_rng()
    enc, br, extra, container = NARROWBAND_CODECS[kind]
    lo = librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=SR, target_sr=resample_to)
    pcm = (np.clip(lo, -1, 1) * 32767).astype("<i2").tobytes()
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
           "-f", "s16le", "-ar", str(resample_to), "-ac", "1", "-i", "pipe:0",
           "-c:a", enc] + (["-b:a", str(br)] if br else []) + list(extra) + \
          ["-f", container, "pipe:1"]
    blob = subprocess.run(cmd, input=pcm, capture_output=True).stdout
    if blob:
        dec = [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
               "-f", "s16le", "-ar", str(resample_to), "-ac", "1", "pipe:1"]
        raw = subprocess.run(dec, input=blob, capture_output=True).stdout
        if raw:
            lo = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    y = librosa.resample(lo, orig_sr=resample_to, target_sr=SR)
    return (y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))).astype(np.float32)


# Probability of taking the narrowband path, and the mix within it. Chosen so the
# simulated bandwidth-delta distribution reproduces the measured p5 and minimum, not
# just the median.
# Tuned against the measured distribution: 2.7 % of real pairs fall below -8 % bandwidth
# and the worst is -35.6 %. A 10 % rate with heavy mu-law/A-law overshot badly (10.7 % in
# the tail, p5 at -49.7 %), so the rate is lower and the mix favours G.722, whose 7 kHz
# band is much closer to the real worst case than G.711's 3.4 kHz.
NARROWBAND_RATE = 0.035
NARROWBAND_MIX = ["g722", "g722", "g722", "g722", "mulaw"]


def rtc_transmit_v2(x, rng=None, narrowband_rate=NARROWBAND_RATE, **opts):
    """The chain with the narrowband tail included.

    `narrowband_rate=0` reproduces the wideband-only behaviour exactly, so the tail is
    itself an ablatable stage.
    """
    rng = rng or np.random.default_rng()
    if narrowband_rate and rng.random() < narrowband_rate:
        kind = NARROWBAND_MIX[int(rng.integers(len(NARROWBAND_MIX)))]
        y = np.asarray(x, dtype=np.float32)
        o = {**DEFAULT, **opts}
        if o["ns"]:
            y = noise_suppression(y, o["ns_strength"], rng)
        if o["agc"]:
            y = agc_drc(y, rng=rng)
        y = narrowband(y, kind, rng)
        if o["plc"]:
            lo, hi = o["loss_rate"] if isinstance(o["loss_rate"], tuple) else (o["loss_rate"],) * 2
            y = packet_loss(y, float(rng.uniform(lo, hi)), rng=rng)
        if o["vad"]:
            y = vad_trim(y, rng)
        if o["agc"]:
            y = normalise_level(y, rng=rng)
        return np.clip(y, -1.0, 1.0).astype(np.float32)
    return rtc_transmit(x, rng=rng, **opts)
