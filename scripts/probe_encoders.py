"""Measure peak GPU memory and step time for each candidate encoder before a long run.

Mimics a real training step at the worst case: the main batch PLUS the PCL pair batch
(2 x BATCH/2 clips) in one graph, bf16 autocast, then an AdamW step -- so the peak matches
what train.py hits on its PCL steps. Synthetic audio, so it measures the GPU only; a small
encoder can still end up dataloader-bound in a real run.

The first row re-measures the exp1 setup (XLS-R-300M, batch 128), whose real peak was
60.5 GiB at 0.44 s/step: if the probe disagrees with that, don't trust the other rows.

    python scripts/probe_encoders.py            # all configs
    python scripts/probe_encoders.py --only 1b  # rows whose name contains "1b"
"""
from __future__ import annotations
import argparse, json, os, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from model import XLSRAasist, parse_layers  # noqa: E402

CUT = 64600
CONFIGS = [
    # name,               hf id,                              layers, grad_ckpt, batch
    ("300m-b128 (exp1)",  "facebook/wav2vec2-xls-r-300m",     "24",   False, 128),
    ("1b-b16",            "facebook/wav2vec2-xls-r-1b",       "last", False, 16),
    ("1b-b32",            "facebook/wav2vec2-xls-r-1b",       "last", False, 32),
    ("1b-ckpt-b32",       "facebook/wav2vec2-xls-r-1b",       "last", True,  32),
    ("1b-ckpt-b48",       "facebook/wav2vec2-xls-r-1b",       "last", True,  48),
    ("1b-ckpt-b64",       "facebook/wav2vec2-xls-r-1b",       "last", True,  64),
    ("mhubert-b128",      "utter-project/mHuBERT-147",        "last", False, 128),
    ("300m-alllayers-b128 (exp6)", "facebook/wav2vec2-xls-r-300m", "1-24", False, 128),
]


def probe(hf, layers, ckpt, batch, steps=5, warmup=2):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = XLSRAasist(hf_name=hf, layers=parse_layers(layers), backend="mamba",
                   mambo_variant="mambo3", condition_head=True, device="cuda",
                   grad_ckpt=ckpt).cuda().train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-6)
    x = torch.randn(batch, CUT, device="cuda")
    pa = torch.randn(max(4, batch // 2), CUT, device="cuda")
    pb = torch.randn(max(4, batch // 2), CUT, device="cuda")
    y = torch.randint(0, 2, (batch,), device="cuda")
    times = []
    for i in range(warmup + steps):
        torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, cond = m(x, return_condition=True)
            loss = torch.nn.functional.cross_entropy(logits.float(), y) + cond.float().mean()
            fa = m.net.ssl_model.extract_feat(pa).mean(1)       # PCL: both sides of a pair
            fb = m.net.ssl_model.extract_feat(pb).mean(1)
            loss = loss + 0.3 * (1 - torch.nn.functional.cosine_similarity(fa, fb).mean())
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.time() - t)
    n = sum(p.numel() for p in m.parameters())
    out = dict(params_m=round(n / 1e6, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1),
               s_per_step=round(sum(times) / len(times), 3),
               utt_per_s=round(batch / (sum(times) / len(times)), 1),
               normalize=m.net.ssl_model.normalize)
    del m, opt, x, pa, pb
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--hf", default="", help="probe just this encoder (HF id or local dir)")
    ap.add_argument("--layers", default="last")
    ap.add_argument("--batches", default="16,24,32,48", help="with --hf: batch sizes to try")
    ap.add_argument("--ckpt", choices=["no", "yes", "both"], default="both")
    ap.add_argument("--out", default="/mnt/rtc-sdd/logs/probe_encoders.json")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    gpu = torch.cuda.get_device_properties(0)
    print(f"[probe] {gpu.name} {gpu.total_memory / 2**30:.0f} GiB")
    res = {}
    configs = CONFIGS
    if a.hf:
        cks = {"no": [False], "yes": [True], "both": [False, True]}[a.ckpt]
        configs = [(f"{os.path.basename(a.hf.rstrip('/'))}-{'ckpt-' if c else ''}b{b}", a.hf, a.layers, c, int(b))
                   for c in cks for b in a.batches.split(",")]
    for name, hf, layers, ckpt, b in configs:
        if a.only and a.only not in name:
            continue
        try:
            r = probe(hf, layers, ckpt, b)
        except torch.cuda.OutOfMemoryError:
            r = {"oom": True}
            torch.cuda.empty_cache()
        res[name] = r
        print(f"  {name:28s} {r}", flush=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"[probe] wrote {a.out}")


if __name__ == "__main__":
    main()
