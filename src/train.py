"""Training loop for RTC-SDD.

Two deliberate departures from the official baseline, both from the survey:
  * Checkpoints are selected on the **challenge metric over a DEGRADED dev set**, not on
    clean dev cross-entropy. Clean performance provably fails to rank systems under RTC
    processing (identical clean EER, 7.5x apart under AEC).
  * The score written out is P(spoof) = softmax(logits)[:, 1], matching harness/metric.py.

Runs politely on a shared GPU: memory is capped and the cap is reported.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "harness"))
from data import ProtocolDataset, ManifestDataset, ROOT          # noqa: E402
from model import XLSRAasist, parse_layers                       # noqa: E402
import metric as MET                                             # noqa: E402


def evaluate(model, loader, device, amp_dtype, condition_head=False):
    model.eval()
    ys, ss, cs, cps = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x, y, cond, sub = batch
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype):
                if condition_head:
                    logits, clog = model(x, return_condition=True)
                    cps.append(clog.float().argmax(1).cpu().numpy())
                else:
                    logits = model(x)
            p = torch.softmax(logits.float(), dim=1)[:, 1]        # P(spoof)
            ss.append(p.cpu().numpy()); ys.append(np.asarray(y)); cs += list(sub)
    y = np.concatenate(ys); s = np.concatenate(ss); c = np.array(cs)
    r = MET.challenge_score(y, s, c)
    r["ece"] = MET.expected_calibration_error(y, s)
    t, best = MET.best_threshold(y, s, c)
    r["best_threshold"] = t
    r["final_at_best_threshold"] = best

    # Per-condition thresholds: the point of the condition head. Clean and noisy want
    # different operating points, and the metric forces one -- unless the model can tell
    # which condition it is in and we remap each separately.
    per = {}
    for name in ("clean", "noisy"):
        m = c == name
        if m.any():
            tt, _ = MET.best_threshold(y[m], s[m])
            per[name] = tt
    if len(per) == 2:
        s2 = s.copy()
        for name, tt in per.items():
            m = c == name
            s2[m] = MET.remap_to_half(s[m], tt)
        r2 = MET.challenge_score(y, s2, c)
        r["per_condition_final"] = r2["final"]
        r["per_condition_clean"] = r2["clean"]
        r["per_condition_noisy"] = r2["noisy"]
        r["thr_clean"], r["thr_noisy"] = per["clean"], per["noisy"]
    if cps:
        cp = np.concatenate(cps)
        truth = (c == "noisy").astype(int)
        r["condition_acc"] = float((cp == truth).mean())
        # ACHIEVABLE version: remap by the condition the model PREDICTS, not the true one.
        # The per-condition numbers above are an oracle; this is what we can actually ship,
        # since reading the condition off an evaluation id is forbidden.
        if len(per) == 2:
            s3 = s.copy()
            for idx, name in ((0, "clean"), (1, "noisy")):
                m = cp == idx
                if m.any():
                    s3[m] = MET.remap_to_half(s[m], per[name])
            r3 = MET.challenge_score(y, s3, c)
            r["pred_condition_final"] = r3["final"]
            r["pred_condition_clean"] = r3["clean"]
            r["pred_condition_noisy"] = r3["noisy"]
    return r, y, s, c


def fmt_eta(sec):
    """Seconds -> '3h05m' / '12m' / '40s'."""
    sec = max(0, int(sec))
    if sec >= 3600:
        return f"{sec // 3600}h{sec % 3600 // 60:02d}m"
    return f"{sec // 60}m" if sec >= 60 else f"{sec}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="1.0_baseline")
    ap.add_argument("--layers", default="24",
                    help="comma list of SSL hidden-state indices; 'last' = final layer at any depth")
    ap.add_argument("--hf-name", default="facebook/wav2vec2-xls-r-300m",
                    help="pretrained SSL encoder (HF id): xls-r-300m (exp1-3), xls-r-1b (exp4), "
                         "utter-project/mHuBERT-147 (exp5)")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient checkpointing in the SSL encoder (needed for XLS-R-1B)")
    ap.add_argument("--extra-train", default="",
                    help="comma list of PROTOCOL:SPLIT appended to the training set, e.g. the "
                         "dev-train half of a dev split: /path/dev_train_label.txt:dev")
    ap.add_argument("--extra-pairs", default="",
                    help="comma list of PAIRS_CSV:SPLIT added to the PCL pairs")
    ap.add_argument("--val-manifest", default="/mnt/rtc-sdd/data/noisy_dev/manifest.csv",
                    help="validation manifest (selection + threshold). With a dev split, the "
                         "HELD-OUT manifest only")
    ap.add_argument("--backend", choices=["aasist", "mamba"], default="aasist")
    ap.add_argument("--mambo-variant", choices=["mambo1","mambo2","mambo3","mambo4"],
                    default="mambo3",
                    help="MamBo block topology; mambo3 is the paper's best")
    ap.add_argument("--bucket-mix", default="",
                    help='e.g. "0.35,0.15,0.35,0.15" for offline-bona, online-bona, '
                         'offline-spoof, online-spoof. Empty = plain balanced sampling')
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--freeze-ssl", action="store_true")
    ap.add_argument("--cut", type=int, default=64600)
    ap.add_argument("--random-crop", action="store_true")
    ap.add_argument("--rawboost", type=int, default=5)
    ap.add_argument("--sim-prob", type=float, default=0.5,
                    help="probability of applying the RTC simulator to an offline training item")
    ap.add_argument("--sim-cache", default="",
                    help="augment/prerender_sim.py output dir; read simulated variants instead of "
                         "running the chain live (the live chain saturates the CPU)")
    ap.add_argument("--gpu-rawboost", action="store_true",
                    help="apply RawBoost to the batch on the GPU (src/rawboost_gpu.py)")
    # NOTE the ordering. The baseline maps spoof->0, bonafide->1 and passes [0.1, 0.9],
    # i.e. it upweights BONAFIDE 9x (the minority class). Our mapping is bonafide->0,
    # spoof->1, so the equivalent string here is "0.9,0.1". Getting this backwards makes
    # the model collapse to predicting spoof for everything.
    # Uniform by default, on evidence. The dataset is 1:4.28 bonafide:spoof, and BOTH
    # extreme weightings collapse the model to a constant prediction:
    #   bonafide-heavy (0.9,0.1) -> predicts all bonafide -> FINAL 0.1532
    #   spoof-heavy    (0.1,0.9) -> predicts all spoof    -> FINAL 0.4503
    # Class weighting is a crude way to move the operating point and it is fragile.
    # The principled route is to train for discrimination and then move the threshold
    # with a monotone remap (harness/metric.remap_to_half), which cannot change ranking
    # but can place the 0.5 cut-off wherever the degraded dev set says it belongs.
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="label smoothing on the spoof CE. Targets become 1-e/2 and e/2, so "
                         "P(spoof) stops being pushed toward 0/1: the cure for a best "
                         "threshold drifting to 1.0 with rising ECE. Condition head unaffected.")
    ap.add_argument("--class-weight", default="0.5,0.5",
                    help="weights for [bonafide, spoof]; uniform by default")
    ap.add_argument("--lr", type=float, default=1e-5, help="lr for the pretrained SSL encoder")
    # The baseline applies ONE lr (1e-6) to everything. That suits a 300M pretrained
    # encoder being nudged, but is ~1000x too low for the randomly-initialised 0.45M
    # AASIST head, which has to learn from scratch. The baseline compensates with up to
    # 100 epochs; we cannot afford that. Diagnostics: the head reaches 93 % on a 128-item
    # overfit set at lr 1e-3 (dropout off) but only 60 % at 1e-5. Separate groups it is.
    # Chosen by overfit sweep on 128 examples (best accuracy over 20 epochs):
    #   enc 1e-6 / head 1e-4 -> 62 %   (the baseline-like setting; too slow)
    #   enc 1e-6 / head 1e-3 -> 75 %
    #   enc 1e-5 / head 1e-3 -> 87 %   <- and still climbing
    #   enc 0    / head 1e-3 -> 65 %   (so the encoder does need to adapt)
    ap.add_argument("--head-lr", type=float, default=1e-3,
                    help="lr for the randomly-initialised backend; 0 = same as --lr")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=14)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=5)
    # Constant LR is why validation oscillates +/-0.08 between checkpoints: the model
    # orbits a minimum rather than settling into it. Cosine decay with a short warmup is
    # the standard fix and matters more than raw epoch count for a long run.
    ap.add_argument("--schedule", choices=["none", "cosine"], default="cosine")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--min-lr-frac", type=float, default=0.05,
                    help="floor as a fraction of the starting lr")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after N validations with no improvement (0 = never)")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full epoch")
    ap.add_argument("--val-limit", type=int, default=1500)
    ap.add_argument("--val-every", type=int, default=800)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpu-mem-gb", type=float, default=24.0)
    ap.add_argument("--tfcl-weight", type=float, default=0.0,
                    help="TFCL: consistency between clean and OUR simulated degradation "
                         "of the same utterance (organisers' method, arXiv 2607.17761)")
    ap.add_argument("--pcl-weight", type=float, default=0.0,
                    help="weight on the paired offline/online consistency loss (0 = off)")
    ap.add_argument("--pcl-every", type=int, default=2,
                    help="apply the paired loss every N steps, to bound its cost")
    ap.add_argument("--condition-head", action="store_true",
                    help="add a second head predicting whether the input is degraded")
    ap.add_argument("--cond-weight", type=float, default=0.3,
                    help="weight on the condition loss")
    ap.add_argument("--balanced-sampling", action="store_true", default=True)
    ap.add_argument("--no-balanced-sampling", dest="balanced_sampling", action="store_false")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="/mnt/rtc-sdd/exp")
    ap.add_argument("--resume", action="store_true",
                    help="continue from last.pt in the experiment dir if present")
    ap.add_argument("--ckpt-every", type=int, default=0,
                    help="also write last.pt every N steps (0 = only at validation)")
    a = ap.parse_args()

    # ---- reproducibility -------------------------------------------------------
    # Every source of randomness is seeded, and the exact code/env/data state is recorded
    # alongside the checkpoint, so any run can be reconstructed later.
    import random as _random
    os.environ["PYTHONHASHSEED"] = str(a.seed)
    _random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    gen = torch.Generator(); gen.manual_seed(a.seed)        # for samplers / shuffling
    device = "cuda"
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(0.95, a.gpu_mem_gb / total_gb))
    free = torch.cuda.mem_get_info()[0] / 2**30
    print(f"[gpu] capping at {a.gpu_mem_gb:.0f} GiB of {total_gb:.0f} GiB "
          f"(currently {free:.1f} GiB free) -- shared box, staying inside budget")

    outdir = os.path.join(a.out, a.exp); os.makedirs(outdir, exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(os.path.join(outdir, "tb"))
    # provenance: args + git state + environment + data fingerprints
    import subprocess as _sp

    def _sh(cmd, default="unknown"):
        try:
            return _sp.run(cmd, shell=True, capture_output=True, text=True,
                           cwd=os.path.dirname(HERE)).stdout.strip() or default
        except Exception:
            return default

    # The GPU box has the project rsynced, not cloned, so `git` is unavailable there.
    # scripts/sync.sh stamps GIT_SHA at sync time; fall back to it.
    _stamp = os.path.join(os.path.dirname(HERE), "GIT_SHA")
    _sha, _dirty = _sh("git rev-parse HEAD"), bool(_sh("git status --porcelain", ""))
    if _sha == "unknown" and os.path.exists(_stamp):
        _txt = open(_stamp).read().split()
        _sha = _txt[0] if _txt else "unknown"
        _dirty = len(_txt) > 1 and _txt[1] == "dirty"

    prov = dict(
        args=vars(a),
        git_commit=_sha,
        git_dirty=_dirty,
        thr_search=MET.threshold_search(),
        git_branch=_sh("git rev-parse --abbrev-ref HEAD"),
        command=" ".join(sys.argv),
        hostname=_sh("hostname"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        started=datetime.now().isoformat(timespec="seconds"),
    )
    json.dump(prov, open(os.path.join(outdir, "config.json"), "w"), indent=2)
    with open(os.path.join(outdir, "pip_freeze.txt"), "w") as f:
        f.write(_sh(f"{sys.executable} -m pip freeze", ""))
    # a runnable re-creation of this exact experiment
    with open(os.path.join(outdir, "reproduce.sh"), "w") as f:
        f.write("#!/usr/bin/env bash\n# regenerated automatically -- see config.json\n")
        f.write(f"# git commit {prov['git_commit']}"
                f"{' (DIRTY TREE -- not exactly reproducible)' if prov['git_dirty'] else ''}\n")
        f.write(f"cd {os.path.dirname(HERE)}\n{sys.executable} {' '.join(sys.argv)}\n")
    os.chmod(os.path.join(outdir, "reproduce.sh"), 0o755)
    print(f"[metric] threshold search: {prov['thr_search']}")
    if prov["git_dirty"]:
        print("[repro] WARNING: working tree is dirty; this run is not exactly reproducible")
    else:
        print(f"[repro] git {prov['git_commit'][:8]} clean")

    layers = parse_layers(a.layers)
    model = XLSRAasist(hf_name=a.hf_name, layers=layers, freeze_ssl=a.freeze_ssl,
                       grad_ckpt=a.grad_ckpt,
                       lora_r=a.lora_r, device=device,
                       condition_head=a.condition_head, backend=a.backend,
                       mambo_variant=a.mambo_variant).to(device)
    print(f"[model] {a.hf_name} layers={layers} lora_r={a.lora_r}"
          f"{' grad-ckpt' if a.grad_ckpt else ''} :: {model.param_summary()}")

    train_ds = ProtocolDataset(f"{ROOT}/data/train_label.txt", "train", cut=a.cut,
                               train=True, rawboost_algo=a.rawboost,
                               random_crop=a.random_crop, seed=a.seed,
                               sim_prob=a.sim_prob, sim_cache=a.sim_cache,
                               gpu_rawboost=a.gpu_rawboost,
                               extra=[tuple(t.rsplit(":", 1)) for t in a.extra_train.split(",") if t])
    val_ds = ManifestDataset(a.val_manifest, cut=a.cut, limit=a.val_limit, seed=a.seed)
    if a.extra_train:
        print(f"[data] extra training sources: {a.extra_train}")
    print(f"[data] val manifest {a.val_manifest}")
    print(f"[data] train {len(train_ds):,}  val {len(val_ds):,} (clean+noisy, 30/70 scored)")
    if a.sim_cache:
        have, want, nv = train_ds.sim_cache_coverage()
        print(f"[data] sim cache {a.sim_cache}: {nv} variants, {have:,}/{want:,} files"
              + ("" if have == want else " -- missing clips are simulated live (slow)"))
    if a.gpu_rawboost:
        from rawboost_gpu import apply as rawboost_gpu
        print(f"[data] RawBoost {a.rawboost} applied on the GPU")

    # Balanced sampling. The data is 81.7 % spoof, and with any loss weighting the model
    # collapses to a constant: uniform weights -> predicts all spoof (train acc 80.3 %,
    # i.e. exactly the majority rate); bonafide-heavy -> predicts all bonafide. Reweighting
    # the LOSS does not fix this, it only changes which constant it picks. Changing what
    # the model SEES does: each batch is drawn ~50/50, so the degenerate solution stops
    # being rewarding. Standard practice for imbalanced detection, and recommended by the
    # noise-aware ADD survey (arXiv 2512.13744).
    if a.bucket_mix:
        from sampler import BucketCycleSampler
        w = [float(v) for v in a.bucket_mix.split(",")]
        mix = {("offline", "bonafide"): w[0], ("online", "bonafide"): w[1],
               ("offline", "spoof"): w[2], ("online", "spoof"): w[3]}
        sampler = BucketCycleSampler(train_ds.items, mix=mix, seed=a.seed)
        rep = sampler.coverage_report()
        print("[data] bucket-cycling sampler (no clip discarded):")
        for k, v in rep.items():
            print(f"       {k[0]:<8}{k[1]:<9} {v['clips']:>6,} clips  "
                  f"{v['seen_per_epoch']:.2f}x/epoch  full pass every "
                  f"{v['epochs_for_full_pass']:.2f} ep")
        tl = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                        num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.workers > 0)
    elif a.balanced_sampling:
        from torch.utils.data import WeightedRandomSampler
        labels = np.array([y for _, y in train_ds.items])
        counts = np.bincount(labels, minlength=2).astype(float)
        w = (1.0 / np.maximum(counts, 1))[labels]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        num_samples=len(labels), replacement=True,
                                        generator=gen)
        print(f"[data] balanced sampling: {int(counts[0]):,} bonafide / {int(counts[1]):,} spoof "
              f"-> ~50/50 per batch")
        tl = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                        num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.workers > 0)
    else:
        tl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True,
                        num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.workers > 0, generator=gen)
    vl = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False,
                    num_workers=max(2, a.workers // 2), pin_memory=True)

    # paired loader for the consistency loss
    pair_iter = None
    if a.pcl_weight > 0:
        from paired import PairedDataset, consistency_loss
        pd = PairedDataset("train", cut=a.cut)
        for t in [t for t in a.extra_pairs.split(",") if t]:
            csv_path, spl = t.rsplit(":", 1)
            pe = PairedDataset(spl, cut=a.cut, pairs_csv=csv_path)
            print(f"[pcl] + {len(pe):,} pairs from {csv_path}")
            pd = torch.utils.data.ConcatDataset([pd, pe])
        print(f"[pcl] {len(pd):,} aligned offline/online pairs, weight {a.pcl_weight}")
        pl = DataLoader(pd, batch_size=max(4, a.batch_size // 2), shuffle=True,
                        num_workers=max(2, a.workers // 2), pin_memory=True,
                        drop_last=True, persistent_workers=True)

        def _cycle(dl):
            while True:
                for b in dl:
                    yield b
        pair_iter = _cycle(pl)

    tfcl_iter = None
    if a.tfcl_weight > 0:
        from paired import SimulatedPairDataset, consistency_loss, cka_loss
        td = SimulatedPairDataset(f"{ROOT}/data/train_label.txt", "train", cut=a.cut,
                                  seed=a.seed)
        print(f"[tfcl] {len(td):,} clean/simulated pairs, weight {a.tfcl_weight} "
              f"(cosine + CKA, lambda per organisers = 0.3)")
        tdl = DataLoader(td, batch_size=max(4, a.batch_size // 2), shuffle=True,
                         num_workers=max(2, a.workers // 2), pin_memory=True,
                         drop_last=True, persistent_workers=True, generator=gen)

        def _cyc(dl):
            while True:
                for b in dl:
                    yield b
        tfcl_iter = _cyc(tdl)

    cw = torch.tensor([float(v) for v in a.class_weight.split(",")], device=device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=a.label_smoothing)
    if a.label_smoothing:
        print(f"[loss] label smoothing {a.label_smoothing} on the spoof CE")
    params = [p for p in model.parameters() if p.requires_grad]
    if a.head_lr and a.head_lr != a.lr:
        enc, head = [], []
        for n_, p_ in model.named_parameters():
            if not p_.requires_grad:
                continue
            (enc if ".ssl_model.model." in n_ else head).append(p_)
        opt = torch.optim.Adam(
            [{"params": enc, "lr": a.lr}, {"params": head, "lr": a.head_lr}],
            weight_decay=a.wd)
        print(f"[optim] encoder {sum(p.numel() for p in enc)/1e6:.1f}M @ lr {a.lr:g} | "
              f"head {sum(p.numel() for p in head)/1e6:.2f}M @ lr {a.head_lr:g}")
    else:
        opt = torch.optim.Adam(params, lr=a.lr, weight_decay=a.wd)
        print(f"[optim] single group, lr {a.lr:g}")
    amp_dtype = torch.bfloat16

    # ---- LR schedule -----------------------------------------------------------
    steps_per_epoch = max(1, len(tl))
    total_steps = a.max_steps if a.max_steps else steps_per_epoch * a.epochs
    warmup = max(1, int(a.warmup_frac * total_steps))
    base_lrs = [g["lr"] for g in opt.param_groups]

    def set_lr(st):
        if a.schedule == "none":
            return
        if st < warmup:
            f = st / warmup
        else:
            prog = min(1.0, (st - warmup) / max(1, total_steps - warmup))
            f = a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + np.cos(np.pi * prog))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f

    if a.schedule != "none":
        print(f"[sched] cosine over {total_steps:,} steps, warmup {warmup:,}, "
              f"floor {a.min_lr_frac:g}x")

    best = -1.0; step = 0; t0 = time.time(); stale = 0; stop = False
    start_epoch = 1

    # ---- resume ----------------------------------------------------------------
    last_path = os.path.join(outdir, "last.pt")
    if a.resume and os.path.exists(last_path):
        # CPU, not `device`: the saved RNG states are ByteTensors that set_rng_state only
        # accepts on the CPU, and mapping the whole checkpoint to CUDA moved them there
        # (TypeError on the first real resume). Weights and optimizer state are copied to
        # their parameters' device by load_state_dict.
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        step = ck.get("step", 0)
        best = ck.get("best", -1.0)
        stale = ck.get("stale", 0)
        start_epoch = ck.get("epoch", 1)
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        np.random.set_state(ck["rng"]["numpy"])
        _random.setstate(ck["rng"]["python"])
        if ck["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["rng"]["cuda"]])
        print(f"[resume] from step {step:,}, epoch {start_epoch}, best {best:.4f}")
    elif a.resume:
        print("[resume] no last.pt found -- starting fresh")

    def save_last(epoch):
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(),
                    "step": step, "best": best, "stale": stale, "epoch": epoch,
                    "provenance": prov,
                    "rng": {"torch": torch.get_rng_state(),
                            "numpy": np.random.get_state(),
                            "python": _random.getstate(),
                            "cuda": torch.cuda.get_rng_state_all()
                            if torch.cuda.is_available() else None}},
                   last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)   # atomic: never a half-written file
    # ETA clock: wall time per step since THIS process started (so a resume doesn't count
    # the time it was down). Validation and checkpointing are included -- they are part
    # of what the remaining steps will cost.
    eta_t0, eta_step0 = time.time(), step
    for ep in range(start_epoch, a.epochs + 1):
        model.train()
        run, seen, correct = 0.0, 0, 0
        ep_t0 = time.time()
        for i, (x, y, cond, _, *rbk) in enumerate(tl):
            x = x.to(device, non_blocking=True); y = y.to(device).long()
            if a.gpu_rawboost and a.rawboost:
                x = rawboost_gpu(x, rbk[0].to(device, non_blocking=True), a.rawboost)
            set_lr(step)
            with torch.autocast("cuda", dtype=amp_dtype):
                if a.condition_head:
                    logits, clog = model(x, return_condition=True)
                    loss = crit(logits, y)
                    loss = loss + a.cond_weight * nn.functional.cross_entropy(
                        clog, cond.to(device).long())
                    loss = loss / a.accum
                else:
                    logits = model(x)
                    loss = crit(logits, y) / a.accum

                # Paired consistency: same utterance before and after a real platform must
                # yield consistent representations. The spoof label is shared, so the CE
                # term keeps the model discriminative while this term removes the channel.
                if tfcl_iter is not None and step % a.pcl_every == 0:
                    ca, cb, cy = next(tfcl_iter)
                    ca, cb = ca.to(device, non_blocking=True), cb.to(device, non_blocking=True)
                    cy = cy.to(device).long()
                    la = model(ca); lb = model(cb)
                    fa = model.net.ssl_model.extract_feat(ca)
                    fb = model.net.ssl_model.extract_feat(cb)
                    # L = CE(clean) + CE(degraded) + lambda*(temporal + frequency)
                    tf = crit(la, cy) + crit(lb, cy)
                    tf = tf + a.tfcl_weight * (consistency_loss(fa, fb) + cka_loss(fa, fb))
                    loss = loss + tf / a.accum

                if pair_iter is not None and step % a.pcl_every == 0:
                    pa, pb, py = next(pair_iter)
                    pa, pb = pa.to(device, non_blocking=True), pb.to(device, non_blocking=True)
                    py = py.to(device).long()
                    fa = model.net.ssl_model.extract_feat(pa)
                    fb = model.net.ssl_model.extract_feat(pb)
                    loss = loss + (a.pcl_weight * consistency_loss(fa, fb)) / a.accum
            loss.backward()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            run += loss.item() * a.accum * len(y); seen += len(y)
            correct += (logits.argmax(1) == y).sum().item()
            step += 1

            if step % 50 == 0:
                now = time.time()
                sps = seen / (now - ep_t0)
                spstep = (now - eta_t0) / max(1, step - eta_step0)
                left_ep = steps_per_epoch - (i + 1)
                left_run = total_steps - step
                done_at = datetime.fromtimestamp(now + left_run * spstep).strftime("%a %H:%M")
                print(f"  ep{ep} step {step:,}/{total_steps:,} loss {run/seen:.4f} "
                      f"acc {100*correct/seen:.1f}% ({sps:.1f} utt/s, {spstep:.2f} s/step, "
                      f"{torch.cuda.max_memory_allocated()/2**30:.1f} GiB peak) | "
                      f"epoch eta {fmt_eta(left_ep * spstep)}, run eta {fmt_eta(left_run * spstep)}"
                      f" (~{done_at}"
                      + (f", sooner if early-stopped" if a.patience else "") + ")",
                      flush=True)
                tb.add_scalar("train/loss", run / seen, step)
                tb.add_scalar("train/acc", 100 * correct / seen, step)

            if step % a.val_every == 0:
                r, *_ = evaluate(model, vl, device, amp_dtype, a.condition_head)
                if "pred_condition_final" in r:
                    print(f"  [val step {step}] PREDICTED-COND final {r['pred_condition_final']:.4f} "
                          f"(clean {r['pred_condition_clean']:.4f} noisy {r['pred_condition_noisy']:.4f})"
                          f"  <- achievable", flush=True)
                if "per_condition_final" in r:
                    print(f"  [val step {step}] PER-COND final {r['per_condition_final']:.4f} "
                          f"(clean {r['per_condition_clean']:.4f} @ {r['thr_clean']:.4f}, "
                          f"noisy {r['per_condition_noisy']:.4f} @ {r['thr_noisy']:.4f})"
                          + (f"  cond-acc {r['condition_acc']:.3f}" if "condition_acc" in r else ""),
                          flush=True)
                print(f"  [val step {step}] clean {r['clean']:.4f} noisy {r['noisy']:.4f} "
                      f"FINAL {r['final']:.4f}  ece {r['ece']:.4f}  "
                      f"(best-threshold {r['best_threshold']:.4f} -> {r['final_at_best_threshold']:.4f})",
                      flush=True)
                for k in ("clean", "noisy", "final", "ece"):
                    tb.add_scalar(f"val/{k}", r[k], step)
                tb.add_scalar("val/final_at_best_threshold", r["final_at_best_threshold"], step)
                # Select on the score AT THE BEST THRESHOLD, not at a fixed 0.5.
                #
                # The dev set is 82 % spoof, so a correctly calibrated model assigns >0.5
                # to nearly everything and fixed-0.5 Macro-F1 collapses to the all-spoof
                # constant (0.4503) regardless of how good the ranking is. Selecting on
                # that number would keep rewarding degenerate checkpoints.
                #
                # `final_at_best_threshold` measures discrimination independently of where
                # the cut-off sits -- and we can always realise it at inference, because a
                # monotone remap moves the operating point without touching ranking
                # (harness/metric.remap_to_half). Fitting that threshold on dev and
                # applying it to evaluation is ordinary calibration, not leakage.
                sel = r["final_at_best_threshold"]
                if sel > best:
                    best = sel
                    torch.save({"model": model.state_dict(), "step": step, "val": r,
                                "threshold": r["best_threshold"], "provenance": prov},
                               os.path.join(outdir, "best.pt"))
                    print(f"    saved best (remapped {best:.4f} @ thr {r['best_threshold']:.4f})",
                          flush=True)
                    stale = 0
                else:
                    stale += 1
                    if a.patience and stale >= a.patience:
                        print(f"  early stop: {stale} validations without improvement",
                              flush=True)
                        stop = True
                save_last(ep)
                model.train()

            if a.ckpt_every and step % a.ckpt_every == 0:
                save_last(ep)

            if stop or (a.max_steps and step >= a.max_steps):
                break
        if stop or (a.max_steps and step >= a.max_steps):
            break

    r, *_ = evaluate(model, vl, device, amp_dtype, a.condition_head)
    print(f"[final] clean {r['clean']:.4f} noisy {r['noisy']:.4f} FINAL {r['final']:.4f}")
    json.dump(r, open(os.path.join(outdir, "final_val.json"), "w"), indent=2)
    tb.close()


if __name__ == "__main__":
    main()
