"""Pre-render the RTC simulator for every OFFLINE training clip, K variants each.

Live simulation (`ProtocolDataset(sim_prob=...)`) costs ~0.5 s of CPU per clip -- it shells
out to ffmpeg several times -- which starves the GPU: at batch 128 the 26 loader workers
saturate the box and the H100 idles half the time. Rendering K variants once and picking
one at random per draw turns the loader back into a file read.

Each variant draws its own noisy condition exactly the way `ProtocolDataset._simulate`
does (uniform over NOISY_CONDITIONS), then runs the same `simulate()` chain.

    out/v0/<uid>, out/v1/<uid>, ...   PCM_16 wav, same relative path as the protocol id
    out/index.tsv                      uid, variant, condition, peak, status

Resumable: existing outputs are skipped, and files are written via rename, so a killed
run never leaves a truncated wav behind.

    python augment/prerender_sim.py --out /mnt/rtc-sdd/data/sim_cache --variants 4
"""
from __future__ import annotations
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/mnt/rtc-sdd/data/rtcfake"
WAV = f"{ROOT}/data/wav"

_bank = None
_sim = None


def _init():
    global _bank, _sim
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from pipeline import simulate, NOISY_CONDITIONS
    from acoustic import NoiseBank
    _sim = (simulate, NOISY_CONDITIONS)
    _bank = NoiseBank()


def _render(job):
    """One clip, all of its missing variants. Returns index rows."""
    idx, uid, base, out, ks, seed = job
    simulate, conds = _sim
    x, sr = sf.read(f"{base}/{uid}", dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    rows = []
    for k in ks:
        dst = f"{out}/v{k}/{uid}"
        rng = np.random.default_rng([seed, idx, k])
        c = conds[int(rng.integers(len(conds)))]
        try:
            y = simulate(x, c, rng=rng, bank=_bank).astype(np.float32)
        except Exception as e:                       # leave it to the live fallback
            rows.append((uid, k, c, 0.0, f"error:{type(e).__name__}"))
            continue
        peak = float(np.abs(y).max()) if len(y) else 0.0
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst[:-4] + f".tmp{os.getpid()}.wav"
        sf.write(tmp, np.clip(y, -1.0, 32767 / 32768), sr, subtype="PCM_16")
        os.replace(tmp, dst)
        rows.append((uid, k, c, peak, "clipped" if peak > 1.0 else "ok"))
    return rows


def _fmt_eta(sec):
    sec = max(0, int(sec))
    if sec >= 3600:
        return f"{sec // 3600}h{sec % 3600 // 60:02d}m"
    return f"{sec // 60}m" if sec >= 60 else f"{sec}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=f"{ROOT}/data/train_label.txt")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="/mnt/rtc-sdd/data/sim_cache")
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0, help="first N offline clips (smoke test)")
    a = ap.parse_args()

    base = f"{WAV}/{a.split}"
    uids = []
    with open(a.protocol, encoding="utf-8") as f:
        for i, line in enumerate(f):
            p = line.split()
            if p and p[0].startswith("offline/"):
                uids.append((i, p[0]))
    if a.limit:
        uids = uids[:a.limit]

    jobs, have = [], 0
    for i, uid in uids:
        ks = [k for k in range(a.variants) if not os.path.exists(f"{a.out}/v{k}/{uid}")]
        have += a.variants - len(ks)
        if ks:
            jobs.append((i, uid, base, a.out, ks, a.seed))
    total = len(uids) * a.variants
    todo = total - have
    print(f"[prerender] {len(uids):,} offline clips x {a.variants} variants = {total:,} files; "
          f"{have:,} already done, {todo:,} to render on {a.workers} workers", flush=True)
    if not jobs:
        return

    os.makedirs(a.out, exist_ok=True)
    done = bad = clipped = 0
    t0 = time.time()
    with open(f"{a.out}/index.tsv", "a") as idx, Pool(a.workers, initializer=_init) as pool:
        for rows in pool.imap_unordered(_render, jobs, chunksize=4):
            for r in rows:
                idx.write("\t".join(str(v) for v in r) + "\n")
                done += 1
                bad += r[4].startswith("error")
                clipped += r[4] == "clipped"
            if done % 2000 < len(rows):
                rate = done / (time.time() - t0)
                left = (todo - done) / rate
                print(f"  {done:,}/{todo:,} ({100 * done / todo:.0f}%)  {rate:.1f} files/s  "
                      f"eta {_fmt_eta(left)} (~{time.strftime('%a %H:%M', time.localtime(time.time() + left))})"
                      f"  (errors {bad}, clipped {clipped})", flush=True)
    print(f"[prerender] done: {done:,} rendered in {(time.time() - t0) / 60:.1f} min, "
          f"{bad} errors (simulated live at train time), {clipped} clipped", flush=True)


if __name__ == "__main__":
    main()
