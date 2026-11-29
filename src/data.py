"""Datasets for RTC-SDD.

Protocol ids are relative to `wav/<split>/`, and are treated as opaque strings -- nothing
is ever parsed out of them (progress ids encode condition, eval ids reportedly do not, and
deriving decisions from evaluation metadata breaks the data-usage rule).
"""
from __future__ import annotations
import csv, os, sys
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

ROOT = "/mnt/rtc-sdd/data/rtcfake"
WAV = f"{ROOT}/data/wav"
SPOOF, BONAFIDE = 1, 0          # matches harness/metric.py
_LBL = {"spoof": SPOOF, "fake": SPOOF, "bonafide": BONAFIDE, "real": BONAFIDE}


def pad_or_crop(x, n, rng=None, random_crop=False):
    if len(x) >= n:
        if random_crop and rng is not None and len(x) > n:
            s = int(rng.integers(0, len(x) - n + 1))
            return x[s:s + n]
        return x[:n]
    reps = int(n / max(len(x), 1)) + 1
    return np.tile(x, reps)[:n]


class ProtocolDataset(Dataset):
    """Official protocol -> (audio, label, id). Optionally RawBoost-augmented."""

    def __init__(self, protocol, split, cut=64600, train=False, rawboost_algo=0,
                 random_crop=False, seed=0, sim_prob=0.0, sim_cache="", gpu_rawboost=False,
                 extra=()):
        """sim_prob: probability of applying the validated RTC simulator to an item.

        This is the point of `augment/` -- the 70 %-weighted noisy evaluation subset has NO
        training data, so the only way to train for it is to manufacture it. The chain is
        applied to OFFLINE (pre-transmission) audio only: online audio has already been
        through a real platform, and transmitting it twice compounds artifacts in a way the
        evaluation set never does.

        sim_cache: directory written by augment/prerender_sim.py (v0/, v1/, ...). A
        simulated draw then reads one pre-rendered variant at random instead of running the
        chain live (~0.5 s CPU per clip); clips missing from the cache still run live.

        gpu_rawboost: only draw the RawBoost filters here and return them as a 5th field;
        the training loop applies them on the GPU (src/rawboost_gpu.py).

        extra: more (protocol, split) sources appended to this one -- e.g. the dev-train
        part of a dev split. Each item keeps its own audio root (wav/<split>/), and ids
        keep their offline/online prefix, so the bucket sampler and the sim cache work
        on the combined list unchanged. Ids must be unique across sources.
        """
        self.items, self.bases = [], []
        for prot, spl in [(protocol, split)] + list(extra):
            n0 = len(self.items)
            with open(prot, encoding="utf-8") as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 2:
                        self.items.append((p[0], _LBL[p[1].lower()]))
                    elif p:
                        self.items.append((p[0], -1))
            self.bases += [f"{WAV}/{spl}"] * (len(self.items) - n0)
        if len({u for u, _ in self.items}) != len(self.items):
            raise ValueError("duplicate utterance ids across training sources")
        self.base = f"{WAV}/{split}"
        self.cut, self.train, self.algo = cut, train, rawboost_algo
        self.random_crop = random_crop
        self.seed = seed
        self.sim_prob = sim_prob
        self.sim_cache = sim_cache
        self._variants = (sorted(d for d in os.listdir(sim_cache) if d[:1] == "v" and d[1:].isdigit())
                          if sim_cache else [])
        if sim_cache and not self._variants:
            raise FileNotFoundError(f"sim cache {sim_cache} has no v*/ variant directories")
        self.gpu_rawboost = gpu_rawboost
        if gpu_rawboost and rawboost_algo:
            from rawboost_gpu import SUPPORTED
            if rawboost_algo not in SUPPORTED:
                raise ValueError(f"gpu RawBoost supports algos {SUPPORTED}, not {rawboost_algo}")
        self._rb = None
        self._sim = None
        self._bank = None
        self._vrng = None

    def __len__(self):
        return len(self.items)

    def sim_cache_coverage(self):
        """(files present, files expected, variants) over the offline training clips."""
        off = [u for u, _ in self.items if u.startswith("offline/")]
        have = sum(os.path.exists(f"{self.sim_cache}/{v}/{u}") for v in self._variants for u in off)
        return have, len(off) * len(self._variants), len(self._variants)

    def _cached_sim(self, uid):
        # Variant choice uses per-worker OS entropy, not the per-index rng: that rng is
        # identical every epoch, so it would pin each clip to a single variant. Created
        # lazily so each forked worker gets its own stream.
        if self._vrng is None:
            self._vrng = np.random.default_rng()
        v = self._variants[int(self._vrng.integers(len(self._variants)))]
        p = f"{self.sim_cache}/{v}/{uid}"
        if not os.path.exists(p):
            return None
        return sf.read(p, dtype="float32")[0]

    def _rb_module(self):
        if self._rb is None:
            base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "baseline", "xlsr_aasist")
            if base not in sys.path:
                sys.path.insert(0, base)
            from utils import RawBoost as RB
            self._rb = RB
        return self._rb

    def _rawboost(self, x, sr, rng):
        if self.algo == 0:
            return x
        RB = self._rb_module()
        a = self.algo
        if a == 1:
            return RB.LnL_convolutive_noise(x, 5, 5, 20, 8000, 100, 1000, 10, 100, 0, 0, 5, 20, sr)
        if a == 2:
            return RB.ISD_additive_noise(x, 10, 2)
        if a == 3:
            return RB.SSI_additive_noise(x, 10, 40, 5, 20, 8000, 100, 1000, 10, 100, 0, 0, sr)
        if a == 5:   # the baseline default: LnL then ISD
            x = RB.LnL_convolutive_noise(x, 5, 5, 20, 8000, 100, 1000, 10, 100, 0, 0, 5, 20, sr)
            return RB.ISD_additive_noise(x, 10, 2)
        return x

    def _simulate(self, x, rng):
        if self._sim is None:
            base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "augment")
            if base not in sys.path:
                sys.path.insert(0, base)
            from pipeline import simulate, NOISY_CONDITIONS
            from acoustic import NoiseBank
            self._sim = (simulate, NOISY_CONDITIONS)
            self._bank = NoiseBank()
        simulate, conds = self._sim
        c = conds[int(rng.integers(len(conds)))]
        try:
            return simulate(x, c, rng=rng, bank=self._bank).astype(np.float32)
        except Exception:
            return x            # never let augmentation kill a training step

    def __getitem__(self, i):
        uid, y = self.items[i]
        x, sr = sf.read(f"{self.bases[i]}/{uid}", dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        # RTC simulation first: acoustic layer, then transmission -- the order the dataset
        # was built in. Only for offline items, and only during training.
        cond = 0                      # 0 = not degraded, 1 = degraded
        if self.train and self.sim_prob and uid.startswith("offline/") \
                and rng.random() < self.sim_prob:
            sim = self._cached_sim(uid) if self.sim_cache else None
            x = sim if sim is not None else self._simulate(x, rng)
            cond = 1
        if self.gpu_rawboost:
            from rawboost_gpu import lnl_kernels, N_F, KLEN
            k = (lnl_kernels(self._rb_module(), sr) if self.train and self.algo in (1, 5)
                 else np.zeros((N_F, KLEN), np.float32))
            x = pad_or_crop(x, self.cut, rng, self.random_crop)
            return torch.from_numpy(np.ascontiguousarray(x)), y, cond, uid, torch.from_numpy(k)
        if self.train and self.algo:
            x = self._rawboost(x, sr, rng).astype(np.float32)
        x = pad_or_crop(x, self.cut, rng, self.random_crop)
        return torch.from_numpy(np.ascontiguousarray(x)), y, cond, uid


class ManifestDataset(Dataset):
    """Our simulated dev manifest: path,label,condition,subset (absolute paths)."""

    def __init__(self, manifest, cut=64600, limit=0, balance=True, seed=0):
        rows = list(csv.DictReader(open(manifest)))
        if limit:
            rng = np.random.default_rng(seed)
            if balance:   # keep the 30/70 clean:noisy structure while subsampling
                cl = [r for r in rows if r["subset"] == "clean"]
                no = [r for r in rows if r["subset"] == "noisy"]
                k = max(1, limit // 2)
                rows = ([cl[i] for i in rng.choice(len(cl), min(k, len(cl)), replace=False)] +
                        [no[i] for i in rng.choice(len(no), min(k, len(no)), replace=False)])
            else:
                rows = [rows[i] for i in rng.choice(len(rows), min(limit, len(rows)), replace=False)]
        self.rows, self.cut = rows, cut

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x, _ = sf.read(r["path"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        x = pad_or_crop(x, self.cut)
        return (torch.from_numpy(np.ascontiguousarray(x)),
                _LBL[r["label"].lower()],
                1 if r["subset"] == "noisy" else 0,
                r["subset"])
