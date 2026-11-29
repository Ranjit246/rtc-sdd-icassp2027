"""Build the simulated noisy dev set -- the 70 % of the score that has no training data.

Mirrors the evaluation set's structure:
  clean subset  = the REAL dev online audio (already transmitted, no added noise)
  noisy subset  = dev OFFLINE audio put through our acoustic layer + RTC chain

Using offline audio as the source for the noisy half is deliberate: the real online
audio has already been transmitted once, and transmitting it twice would compound
artifacts in a way the evaluation set never does.

Writes a manifest with the condition per utterance so the harness can score the two
subsets separately. Condition is recorded because WE generated it -- it is never parsed
from an official protocol path.
"""
import argparse, csv, os, sys, warnings
import numpy as np, soundfile as sf
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "augment"))
warnings.filterwarnings("ignore")

ROOT = "/mnt/rtc-sdd/data/rtcfake"
# protocol ids are relative to wav/<split>/, not wav/
WAV = f"{ROOT}/data/wav/dev"


def _one(job):
    import numpy as np
    from acoustic import NoiseBank
    from pipeline import simulate, NOISY_CONDITIONS
    uid, label, seed, outdir = job
    rng = np.random.default_rng(seed)
    bank = _one._bank = getattr(_one, "_bank", None) or NoiseBank()
    cond = NOISY_CONDITIONS[int(rng.integers(len(NOISY_CONDITIONS)))]
    try:
        x, sr = sf.read(f"{WAV}/{uid}", dtype="float32")
    except Exception as e:
        return ("ERROR", f"{WAV}/{uid}", str(e))
    if x.ndim > 1:
        x = x.mean(1)
    y = simulate(x, cond, rng=rng, bank=bank)
    rel = uid.replace("/", "__")
    out = f"{outdir}/{rel}"
    sf.write(out, y, 16000, subtype="PCM_16")
    return (out, label, cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="/mnt/rtc-sdd/data/noisy_dev")
    a = ap.parse_args()

    os.makedirs(f"{a.out}/audio", exist_ok=True)
    rows = []
    for line in open(f"{ROOT}/data/dev_label.txt"):
        p = line.split()
        if len(p) == 2 and p[0].startswith("offline/"):
            rows.append((p[0], p[1]))
    if a.limit:
        rows = rows[:a.limit]
    print(f"simulating {len(rows)} noisy dev utterances with {a.workers} workers")

    jobs = [(uid, lab, i, f"{a.out}/audio") for i, (uid, lab) in enumerate(rows)]
    done = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        errs = 0
        for i, r in enumerate(ex.map(_one, jobs, chunksize=16)):
            if r and r[0] == "ERROR":
                errs += 1
                if errs <= 3:
                    print(f"  ERROR {r[1]}: {r[2]}", flush=True)
            elif r:
                done.append(r)
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(jobs)}", flush=True)

    with open(f"{a.out}/manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "condition", "subset"])
        for path, lab, cond in done:
            w.writerow([path, lab, cond, "noisy"])
        # clean half: the real dev ONLINE audio, already transmitted
        for line in open(f"{ROOT}/data/dev_label.txt"):
            p = line.split()
            if len(p) == 2 and p[0].startswith("online/"):
                w.writerow([f"{WAV}/{p[0]}", p[1], "clean", "clean"])
    print(f"wrote {a.out}/manifest.csv  ({len(done)} simulated noisy, {errs} errors)")


if __name__ == "__main__":
    main()
