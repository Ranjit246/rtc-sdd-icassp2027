"""Tests for the submission packager -- it must catch bad files before they cost an attempt."""
import os, subprocess, sys, tempfile, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
PY_ = sys.executable

def run(scores_lines, proto_lines, force=False):
    d = tempfile.mkdtemp()
    s, p, o = f"{d}/s.txt", f"{d}/p.txt", f"{d}/sub.zip"
    open(s, "w").write("".join(scores_lines)); open(p, "w").write("".join(proto_lines))
    cmd = [PY_, f"{HERE}/make_submission.py", "--scores", s, "--protocol", p, "--out", o]
    if force: cmd.append("--force")
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr, o

proto = [f"clean/online/zh/P_{i:06d}.wav\n" for i in range(5)]
def check(name, cond):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"); assert cond, name

print("submission packager")
ok_scores = [f"clean/online/zh/P_{i:06d}.wav {0.1*i:.4f}\n" for i in range(5)]
rc, out, z = run(ok_scores, proto)
check("valid file packages", rc == 0 and os.path.exists(z))
with zipfile.ZipFile(z) as zf:
    check("scores.txt at zip root", zf.namelist() == ["scores.txt"])
    check("all lines present", len(zf.read("scores.txt").decode().strip().split("\n")) == 5)

rc, out, _ = run(ok_scores[:3], proto)
check("rejects missing ids", rc == 1 and "have no score" in out)

rc, out, _ = run(ok_scores + ["bogus/id.wav 0.5\n"], proto)
check("rejects extra ids", rc == 1 and "not in the protocol" in out)

rc, out, _ = run([f"clean/online/zh/P_{i:06d}.wav 1.5\n" for i in range(5)], proto)
check("rejects out-of-range scores", rc == 1 and "outside [0,1]" in out)

rc, out, _ = run([f"clean/online/zh/P_{i:06d}.wav 0.9\n" for i in range(5)], proto)
check("rejects a collapsed model", rc == 1 and "ALL scores identical" in out)

rc, out, _ = run(ok_scores[:3], proto, force=True)
check("--force overrides", rc == 0)
print("\nALL TESTS PASSED")
