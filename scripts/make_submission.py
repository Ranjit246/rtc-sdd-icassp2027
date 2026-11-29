"""Package a Codabench submission, validating it before it can waste an attempt.

Submission budget is scarce -- 120 on progress, and only **10** on the final phase -- so a
malformed file is expensive. Everything that can be checked offline is checked here:

  * every protocol id present exactly once, none extra, none missing
  * scores finite and inside [0, 1]
  * file named exactly `scores.txt`, at the ZIP root
  * ids written verbatim, never reformatted

Ids are treated as opaque strings throughout. The progress protocol encodes condition and
language in the path and the evaluation protocol reportedly does not (FAQ Q12), so parsing
them would be both a rules violation and a correctness bug waiting for the final phase.
"""
from __future__ import annotations
import argparse, os, sys, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "harness"))
import metric as MET  # noqa: E402


def validate(protocol_path, scores, strict=True):
    ids, _ = MET.read_protocol(protocol_path, labelled=False)
    problems = []

    missing = [u for u in ids if u not in scores]
    extra = [k for k in scores if k not in set(ids)]
    if missing:
        problems.append(f"{len(missing)} protocol ids have no score (e.g. {missing[:2]})")
    if extra:
        problems.append(f"{len(extra)} scores are not in the protocol (e.g. {extra[:2]})")

    vals = np.array([scores[u] for u in ids if u in scores], dtype=float)
    if len(vals):
        if not np.isfinite(vals).all():
            problems.append(f"{int((~np.isfinite(vals)).sum())} non-finite scores")
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        if lo < 0 or hi > 1:
            problems.append(f"scores outside [0,1]: min {lo:.4f} max {hi:.4f}")
        if np.allclose(vals, vals[0]):
            problems.append(f"ALL scores identical ({vals[0]:.4f}) -- a collapsed model")
    else:
        problems.append("no scores matched the protocol at all")

    return ids, problems, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="two-column 'id score' file")
    ap.add_argument("--protocol", required=True, help="official protocol to validate against")
    ap.add_argument("--out", default="submission.zip")
    ap.add_argument("--force", action="store_true", help="package despite problems")
    a = ap.parse_args()

    scores = MET.read_scores(a.scores)
    print(f"read {len(scores):,} scores from {a.scores}")
    ids, problems, vals = validate(a.protocol, scores)
    print(f"protocol has {len(ids):,} utterances")

    if len(vals):
        print(f"score distribution: min {vals.min():.4f}  p25 {np.percentile(vals,25):.4f}  "
              f"median {np.median(vals):.4f}  p75 {np.percentile(vals,75):.4f}  max {vals.max():.4f}")
        print(f"fraction above the 0.5 threshold: {100*np.mean(vals >= 0.5):.1f} %")

    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  ✗ {p}")
        if not a.force:
            print("\nNot packaging. Fix these, or pass --force if you are certain.")
            return 1
        print("\n--force given; packaging anyway.")
    else:
        print("\n  ✓ all checks passed")

    # scores.txt at the ZIP ROOT, ids verbatim and in protocol order
    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)) or ".", "scores.txt")
    with open(tmp, "w", encoding="utf-8") as f:
        for u in ids:
            f.write(f"{u} {scores.get(u, 0.5):.10f}\n")
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(tmp, arcname="scores.txt")
    os.remove(tmp)
    size = os.path.getsize(a.out)
    print(f"\nwrote {a.out} ({size/1024:.1f} KiB), containing scores.txt with {len(ids):,} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
