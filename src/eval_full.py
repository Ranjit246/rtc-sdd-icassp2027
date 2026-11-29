"""Evaluate a checkpoint on the FULL dev manifest and report every calibration option.

Needed because per-checkpoint validation on a 1,500-item subset swings +/-0.08, which is
the same magnitude as the effects we are trying to measure. The full set is ~15k items.

Reports three numbers, which must not be confused:
  single      -- one global threshold. What we can ship with no condition head.
  oracle      -- per-condition thresholds using the TRUE condition. An upper bound only;
                 reading the condition off an evaluation id is forbidden.
  predicted   -- per-condition thresholds using the condition the MODEL predicts. This is
                 the achievable number, and the one the contribution rests on.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "harness"))
from data import ManifestDataset        # noqa: E402
from model import XLSRAasist, parse_layers            # noqa: E402
import metric as MET                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="/mnt/rtc-sdd/data/noisy_dev/manifest.csv")
    ap.add_argument("--layers", default="24")
    ap.add_argument("--hf-name", default="facebook/wav2vec2-xls-r-300m",
                    help="MUST match the encoder the checkpoint was trained with")
    ap.add_argument("--condition-head", action="store_true")
    ap.add_argument("--backend", choices=["aasist", "mamba"], default="aasist",
                    help="MUST match the backend the checkpoint was trained with")
    ap.add_argument("--mambo-variant", choices=["mambo1", "mambo2", "mambo3", "mambo4"],
                    default="mambo3")
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-mem-gb", type=float, default=14.0)
    ap.add_argument("--save-thresholds", default="")
    a = ap.parse_args()

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(0.95, a.gpu_mem_gb / total))
    dev = "cuda"

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = XLSRAasist(hf_name=a.hf_name, layers=parse_layers(a.layers), device=dev,
                       condition_head=a.condition_head, backend=a.backend,
                       mambo_variant=a.mambo_variant).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"[ckpt] {a.ckpt}  step {ck.get('step')}")

    ds = ManifestDataset(a.manifest, limit=a.limit, seed=0)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                    num_workers=a.workers, pin_memory=True)
    print(f"[data] {len(ds):,} items")

    ys, ss, cs, cps = [], [], [], []
    with torch.no_grad():
        for x, y, cond, sub in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if a.condition_head:
                    logits, clog = model(x, return_condition=True)
                    cps.append(clog.float().argmax(1).cpu().numpy())
                else:
                    logits = model(x)
            ss.append(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
            ys.append(np.asarray(y)); cs += list(sub)
    y = np.concatenate(ys); s = np.concatenate(ss); c = np.array(cs)
    print(f"[scores] median {np.median(s):.4f}  above 0.5: {100*np.mean(s>=0.5):.1f} %")

    out = {}
    print(f"[metric] threshold search: {MET.threshold_search()}")
    t, best = MET.best_threshold(y, s, c)
    out["single"] = dict(final=best, threshold=float(t))
    print(f"\n  single threshold   final {best:.4f}  @ {t:.4f}")

    per = {}
    for name in ("clean", "noisy"):
        m = c == name
        if m.any():
            per[name], _ = MET.best_threshold(y[m], s[m])
    if len(per) == 2:
        s2 = s.copy()
        for name, tt in per.items():
            s2[c == name] = MET.remap_to_half(s[c == name], tt)
        r = MET.challenge_score(y, s2, c)
        out["oracle"] = dict(final=r["final"], clean=r["clean"], noisy=r["noisy"],
                             thr_clean=float(per["clean"]), thr_noisy=float(per["noisy"]))
        print(f"  oracle per-cond    final {r['final']:.4f}  "
              f"(clean {r['clean']:.4f} @ {per['clean']:.4f}, "
              f"noisy {r['noisy']:.4f} @ {per['noisy']:.4f})   <- upper bound only")

    if cps:
        cp = np.concatenate(cps)
        acc = float((cp == (c == "noisy").astype(int)).mean())
        s3 = s.copy()
        for idx, name in ((0, "clean"), (1, "noisy")):
            m = cp == idx
            if m.any():
                s3[m] = MET.remap_to_half(s[m], per[name])
        r = MET.challenge_score(y, s3, c)
        out["predicted"] = dict(final=r["final"], clean=r["clean"], noisy=r["noisy"],
                                condition_acc=acc)
        print(f"  PREDICTED per-cond final {r['final']:.4f}  "
              f"(clean {r['clean']:.4f}, noisy {r['noisy']:.4f})  "
              f"cond-acc {acc:.3f}   <- ACHIEVABLE")
        gain = r["final"] - best
        print(f"\n  calibration gain over a single threshold: {gain:+.4f}")

    if a.save_thresholds:
        json.dump(out, open(a.save_thresholds, "w"), indent=2)
        print(f"\n  thresholds written to {a.save_thresholds}")


if __name__ == "__main__":
    main()
