"""RawBoost (Tak et al., ICASSP 2022) with the expensive half on the GPU.

The CPU version costs ~100 ms per clip, almost all of it in `scipy.signal.lfilter` running
five 100-500 tap FIR filters over the whole utterance. Drawing those filters is cheap
(~2 ms), so the split is:

    loader worker   lnl_kernels()   draw the N_f random notch filters, exactly as
                                    RawBoost.genNotchCoeffs does, placed in a fixed-size
                                    kernel so they collate into a (B, N_f, KLEN) tensor
    training loop   apply()         FIR-filter the whole batch with one FFT, then ISD

Only the algorithms the experiments use are supported: 1 (LnL), 2 (ISD), 5 (LnL -> ISD),
with the baseline parameters hard-wired in `ProtocolDataset._rawboost`.

Differences from the CPU path, all small: it runs on the cropped `cut`-sample segment
rather than the full clip, so the mean removal and the "rescale if it clips"
normalisation see the crop, and the last ~15 ms have no right-hand filter context; and
ISD picks positions i.i.d. with probability beta/100 instead of exactly
round(len * beta/100) of them.
"""
from __future__ import annotations
import numpy as np
import torch

N_F = 5                 # LnL: x, x^2, ... x^5
KLEN = 512              # combined notch filter is at most 5 * 99 - 4 = 491 taps
CENTRE = KLEN // 2
ISD_P, ISD_G = 10, 2    # ISD_additive_noise(x, 10, 2)
SUPPORTED = (1, 2, 5)


def lnl_kernels(RB, fs=16000):
    """The N_f filters LnL_convolutive_noise would draw, aligned for `apply`.

    filterFIR returns full_conv(x, b)[t + (len(b)+1)//2]; shifting b so that offset lands
    on CENTRE lets every filter, whatever its length, share one output slice.
    """
    out = np.zeros((N_F, KLEN), np.float32)
    minG, maxG = 0, 0
    for i in range(N_F):
        if i == 1:      # nonlinear terms are attenuated, as in LnL_convolutive_noise
            minG, maxG = minG - 5, maxG - 20
        b = RB.genNotchCoeffs(5, 20, 8000, 100, 1000, 10, 100, minG, maxG, fs)
        s = CENTRE - (len(b) + 1) // 2
        out[i, s:s + len(b)] = b
    return out


def _norm(y):
    """normWav(y, 0): rescale only the items that exceed full scale."""
    m = y.abs().amax(1, keepdim=True)
    return torch.where(m > 1, y / m, y)


@torch.no_grad()
def apply(x, kernels, algo):
    """x (B, T) on the GPU, kernels (B, N_F, KLEN) from `lnl_kernels`. fp32 throughout."""
    x = x.float()
    B, T = x.shape
    if algo in (1, 5):
        p = torch.stack([x ** (i + 1) for i in range(N_F)], 1)
        n = 1 << (T + KLEN - 1 - 1).bit_length()          # linear, not circular, conv
        Y = torch.fft.rfft(p, n) * torch.fft.rfft(kernels.to(x.device).float(), n)
        y = torch.fft.irfft(Y.sum(1), n)[:, CENTRE:CENTRE + T]
        x = _norm(y - y.mean(1, keepdim=True))
    if algo in (2, 5):
        beta = torch.rand(B, 1, device=x.device) * ISD_P
        hit = torch.rand(B, T, device=x.device) < beta / 100
        f_r = (2 * torch.rand(B, T, device=x.device) - 1) * (2 * torch.rand(B, T, device=x.device) - 1)
        x = _norm(x + hit * ISD_G * x * f_r)
    return x
