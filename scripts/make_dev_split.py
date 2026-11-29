"""Split the official dev set into dev-train (added to training) and dev-heldout (selection).

Why: dev contains an RTC platform that train does not (3 platforms vs 2, see
docs/RTC_MEASUREMENT.md), and the rules allow training on dev (docs/RULES.md). But the
dev-fitted threshold is most of our score, so part of dev must stay held out for checkpoint
selection and threshold fitting.

Leakage control -- the part that matters:
  * Clips are grouped by the offline/online pair file with union-find, so an utterance's
    offline and transmitted versions always land on the same side.
  * The split is stratified by (language, label) over GROUPS, seeded, so both sides keep
    dev's class and language mix.
  * The held-out validation manifest is the existing simulated noisy-dev manifest filtered
    to held-out utterances only -- the noisy rows are simulated OFFLINE clips, the clean rows
    are the real online clips, and both are mapped back to their dev ids before filtering.

Outputs (in --out):
  dev_train_label.txt        protocol lines for the training side       -> --extra-train
  dev_heldout_label.txt      protocol lines for the held-out side
  dev_train_pairs.csv        pairs file, training side only             -> --extra-pairs
  heldout_manifest.csv       noisy-dev manifest rows, held-out only     -> --val-manifest
  split.json                 counts, seed, fraction, and the leakage checks' results

    python scripts/make_dev_split.py --frac 0.7 --seed 2027
"""
from __future__ import annotations
import argparse, csv, json, os, random
from collections import Counter, defaultdict

ROOT = "/mnt/rtc-sdd/data/rtcfake/data"
NOISY_DEV = "/mnt/rtc-sdd/data/noisy_dev/manifest.csv"


def manifest_uid(path: str) -> str:
    """Map a noisy-dev manifest path back to its dev protocol id."""
    if "/wav/dev/" in path:                        # clean rows: the real online clip
        return path.split("/wav/dev/", 1)[1]
    name = os.path.basename(path)                  # noisy rows: offline__en__Dev_000000.wav
    return name.replace("__", "/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.7, help="fraction of dev clips to TRAIN on")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="/mnt/rtc-sdd/data/dev_split")
    a = ap.parse_args()

    labels = {}
    for line in open(f"{ROOT}/dev_label.txt", encoding="utf-8"):
        p = line.split()
        if len(p) >= 2:
            labels[p[0]] = p[1]
    pair_rows = list(csv.DictReader(open(f"{ROOT}/meta/dev_offline_online_pairs.csv")))

    # ---- union-find over the pair file: one group per utterance --------------------
    parent = {u: u for u in labels}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for r in pair_rows:
        off = r["offline_id"].split("/", 1)[1]
        on = r["online_id"].split("/", 1)[1] if r["online_id"] else ""
        if on and off in parent and on in parent:
            parent[find(off)] = find(on)
    groups = defaultdict(list)
    for u in labels:
        groups[find(u)].append(u)

    # every clip in a group must share label and language, or the stratum is ambiguous
    def lang(u):
        return u.split("/")[1]
    strata = defaultdict(list)
    for g, us in groups.items():
        ls = {labels[u] for u in us}
        gs = {lang(u) for u in us}
        assert len(ls) == 1 and len(gs) == 1, f"mixed group {us}"
        strata[(gs.pop(), ls.pop())].append(g)

    # ---- stratified, seeded split over groups ----------------------------------------
    rng = random.Random(a.seed)
    train_u, held_u = set(), set()
    for key in sorted(strata):
        gl = sorted(strata[key])
        rng.shuffle(gl)
        total = sum(len(groups[g]) for g in gl)
        n = 0
        for g in gl:
            (train_u if n < a.frac * total else held_u).update(groups[g])
            n += len(groups[g])

    # ---- outputs ------------------------------------------------------------------------
    os.makedirs(a.out, exist_ok=True)
    order = list(labels)                           # keep protocol order
    for name, keep in [("dev_train_label.txt", train_u), ("dev_heldout_label.txt", held_u)]:
        with open(f"{a.out}/{name}", "w", encoding="utf-8") as f:
            for u in order:
                if u in keep:
                    f.write(f"{u} {labels[u]}\n")
    with open(f"{a.out}/dev_train_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["offline_id", "online_id"])
        w.writeheader()
        for r in pair_rows:
            if r["offline_id"].split("/", 1)[1] in train_u:
                w.writerow({"offline_id": r["offline_id"], "online_id": r["online_id"]})
    rows = list(csv.DictReader(open(NOISY_DEV)))
    held_rows = [r for r in rows if manifest_uid(r["path"]) in held_u]
    with open(f"{a.out}/heldout_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(held_rows)

    # ---- leakage checks: fail loudly, record the result ---------------------------------
    checks = {}
    checks["disjoint"] = not (train_u & held_u)
    checks["covers_dev"] = (train_u | held_u) == set(labels)
    split_pairs = 0
    for r in pair_rows:
        off = r["offline_id"].split("/", 1)[1]
        on = r["online_id"].split("/", 1)[1] if r["online_id"] else None
        if on and ((off in train_u) != (on in train_u)):
            split_pairs += 1
    checks["no_pair_split_across_sides"] = split_pairs == 0
    mapped = [manifest_uid(r["path"]) for r in rows]
    checks["every_manifest_row_maps_to_a_dev_id"] = all(u in labels for u in mapped)
    checks["heldout_manifest_has_no_train_ids"] = not any(
        manifest_uid(r["path"]) in train_u for r in held_rows)
    failed = [k for k, v in checks.items() if not v]

    def mix(us):
        c = Counter((lang(u), labels[u], u.split("/")[0]) for u in us)
        return {"/".join(k): v for k, v in sorted(c.items())}

    summary = dict(seed=a.seed, frac=a.frac, groups=len(groups),
                   train_clips=len(train_u), heldout_clips=len(held_u),
                   heldout_manifest_rows=len(held_rows),
                   heldout_manifest_subsets=dict(Counter(r["subset"] for r in held_rows)),
                   train_pairs=sum(1 for r in pair_rows if r["offline_id"].split("/", 1)[1] in train_u),
                   train_mix=mix(train_u), heldout_mix=mix(held_u), checks=checks)
    json.dump(summary, open(f"{a.out}/split.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_mix")}, indent=2))
    if failed:
        raise SystemExit(f"LEAKAGE CHECK FAILED: {failed}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
