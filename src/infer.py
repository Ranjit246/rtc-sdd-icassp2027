"""Score an official protocol with a trained checkpoint and write `id score`.

Two things this does that matter:

  * Applies the monotone remap fitted on the degraded dev set, so the competition's fixed
    0.5 cut-off lands where dev says it should. Ranking is unchanged by construction; only
    the operating point moves. Fitting a threshold on dev and applying it to evaluation is
    ordinary calibration.
  * Treats utterance ids as opaque strings. Progress ids encode condition and language,
    evaluation ids reportedly do not, and deriving anything from them breaks the rules.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "harness"))
from model import XLSRAasist, parse_layers          # noqa: E402
from data import pad_or_crop          # noqa: E402
import metric as MET                  # noqa: E402


class EvalSet(Dataset):
    """Returns `n_chunks` crops per utterance, so the whole clip is scored.

    The baseline scores only the first 64600 samples (4.03 s) of a ~7 s median utterance,
    discarding roughly 40 % of every clip at inference. Both backends accept variable
    length, so chunking and averaging is free -- no retraining, no rule issue.
    """

    def __init__(self, ids, base, cut, n_chunks=1):
        self.ids, self.base, self.cut, self.n = ids, base, cut, n_chunks

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        u = self.ids[i]
        x, _ = sf.read(f"{self.base}/{u}", dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if self.n == 1 or len(x) <= self.cut:
            crops = [pad_or_crop(x, self.cut)]
        else:
            # evenly spaced, overlapping where the clip is shorter than n*cut
            starts = np.linspace(0, len(x) - self.cut, self.n).astype(int)
            crops = [x[s:s + self.cut] for s in starts]
        while len(crops) < self.n:
            crops.append(crops[-1])
        return torch.from_numpy(np.ascontiguousarray(np.stack(crops))), u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="24")
    ap.add_argument("--hf-name", default="facebook/wav2vec2-xls-r-300m",
                    help="MUST match the encoder the checkpoint was trained with")
    ap.add_argument("--backend", choices=["aasist", "mamba"], default="aasist",
                    help="MUST match the backend the checkpoint was trained with")
    ap.add_argument("--mambo-variant", choices=["mambo1","mambo2","mambo3","mambo4"],
                    default="mambo3",
                    help="MamBo block topology; mambo3 is the paper's best")
    ap.add_argument("--condition-head", action="store_true",
                    help="set if the checkpoint was trained with a condition head")
    ap.add_argument("--cut", type=int, default=64600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunks", type=int, default=1,
                    help="crops per utterance; >1 scores the whole clip and averages")
    ap.add_argument("--no-remap", action="store_true", help="write raw P(spoof)")
    ap.add_argument("--gpu-mem-gb", type=float, default=24.0)
    a = ap.parse_args()

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(0.95, a.gpu_mem_gb / total))
    dev = "cuda"

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    thr = float(ck.get("threshold", 0.5))
    print(f"[ckpt] {a.ckpt}")
    print(f"       step {ck.get('step')}  dev remapped {ck.get('val', {}).get('final_at_best_threshold')}")
    print(f"       fitted threshold {thr:.4f}")

    model = XLSRAasist(hf_name=a.hf_name, layers=parse_layers(a.layers), device=dev,
                       condition_head=a.condition_head, backend=a.backend,
                       mambo_variant=a.mambo_variant).to(dev)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        # a silent mismatch would score a half-initialised model, so fail loudly
        raise SystemExit(
            f"checkpoint does not match this architecture\n"
            f"  missing keys    : {len(missing)} (e.g. {missing[:2]})\n"
            f"  unexpected keys : {len(unexpected)} (e.g. {unexpected[:2]})\n"
            f"  check --backend ({a.backend}), --layers ({a.layers}) and "
            f"--condition-head against how this checkpoint was trained")
    model.eval()

    ids, _ = MET.read_protocol(a.protocol, labelled=False)
    print(f"[data] {len(ids):,} utterances from {a.protocol}")
    dl = DataLoader(EvalSet(ids, a.audio_root, a.cut, a.chunks),
                    batch_size=max(1, a.batch_size // a.chunks),
                    shuffle=False, num_workers=a.workers, pin_memory=True)
    if a.chunks > 1:
        print(f"[infer] {a.chunks} chunks per utterance, averaged")

    out, seen = {}, 0
    with torch.no_grad():
        for x, us in dl:
            x = x.to(dev, non_blocking=True)
            B, C, L = x.shape
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.reshape(B * C, L))
            p = torch.softmax(logits.float(), dim=1)[:, 1]                 # P(spoof)
            p = p.reshape(B, C).mean(1).cpu().numpy()                      # average chunks
            for u, s in zip(us, p):
                out[u] = float(s)
            seen += len(us)
            if seen % 3200 == 0:
                print(f"  {seen:,}/{len(ids):,}", flush=True)

    raw = np.array([out[u] for u in ids])
    print(f"[raw]  median {np.median(raw):.4f}  above 0.5: {100*np.mean(raw>=0.5):.1f} %")

    if not a.no_remap:
        remapped = MET.remap_to_half(raw, thr)
        for u, s in zip(ids, remapped):
            out[u] = float(s)
        print(f"[remap] threshold {thr:.4f} -> 0.5; now above 0.5: "
              f"{100*np.mean(remapped>=0.5):.1f} %")

    with open(a.out, "w", encoding="utf-8") as f:
        for u in ids:
            f.write(f"{u} {out[u]:.10f}\n")
    print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
