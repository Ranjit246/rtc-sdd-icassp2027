"""Bucket-cycling sampler: hit a target batch mix without discarding any data.

`WeightedRandomSampler(replacement=True)` draws i.i.d., so an under-weighted bucket loses
clips to chance -- at a 0.38x rate roughly a third of them are never seen in a given epoch.
This sampler instead keeps a shuffled cycle per bucket and draws *which bucket* by the
target proportion. Every clip in every bucket is used; scarce buckets simply cycle more
often, and nothing is permanently skipped.

Default target mirrors the scoring: 50/50 bonafide:spoof and 70/30 noisy:clean.
"noisy" can only come from OFFLINE audio (online has already been transmitted once, and
transmitting twice produces damage the evaluation set never contains); "clean" comes from
ONLINE audio, because the evaluation clean subset is clean-online.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Sampler

DEFAULT_MIX = {
    ("offline", "bonafide"): 0.35,   # real, will be degraded by the simulator
    ("online",  "bonafide"): 0.15,   # real, already transmitted, left clean
    ("offline", "spoof"):    0.35,   # fake, will be degraded
    ("online",  "spoof"):    0.15,   # fake, left clean
}


class BucketCycleSampler(Sampler):
    def __init__(self, items, mix=None, num_samples=None, seed=0):
        """items: list of (utt_id, label) as held by ProtocolDataset.

        label: 1 = spoof, 0 = bonafide. Bucket is read from the id prefix
        (`offline/...` or `online/...`) -- training metadata, not evaluation metadata.
        """
        self.mix = dict(mix or DEFAULT_MIX)
        self.buckets, self.keys = {}, []
        for i, (uid, y) in enumerate(items):
            k = ("offline" if uid.startswith("offline/") else "online",
                 "spoof" if y == 1 else "bonafide")
            self.buckets.setdefault(k, []).append(i)
        # drop any bucket the data does not contain, renormalise the rest
        self.mix = {k: v for k, v in self.mix.items() if k in self.buckets}
        tot = sum(self.mix.values())
        self.mix = {k: v / tot for k, v in self.mix.items()}
        self.keys = list(self.mix)
        self.p = np.array([self.mix[k] for k in self.keys])
        self.n = num_samples or len(items)
        self.rng = np.random.default_rng(seed)
        self._cursor = {k: 0 for k in self.keys}
        self._order = {k: self.rng.permutation(self.buckets[k]) for k in self.keys}

    def _next(self, k):
        if self._cursor[k] >= len(self._order[k]):          # cycle exhausted -> reshuffle
            self._order[k] = self.rng.permutation(self.buckets[k])
            self._cursor[k] = 0
        i = self._order[k][self._cursor[k]]
        self._cursor[k] += 1
        return int(i)

    def __iter__(self):
        picks = self.rng.choice(len(self.keys), size=self.n, p=self.p)
        for j in picks:
            yield self._next(self.keys[j])

    def __len__(self):
        return self.n

    def coverage_report(self):
        """Draws per clip per epoch, and how many epochs for a full pass of each bucket."""
        out = {}
        for k in self.keys:
            n_clips = len(self.buckets[k])
            draws = self.mix[k] * self.n
            out[k] = dict(clips=n_clips, draws_per_epoch=draws,
                          seen_per_epoch=draws / n_clips,
                          epochs_for_full_pass=max(1.0, n_clips / draws))
        return out
