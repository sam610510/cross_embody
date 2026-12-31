"""
Summary table + paired tests for the eval_tf.sh logs (protocol section 10).

Reads <dir>/<task>_<arm>_<posture>_s<seed>.log, takes the per-episode outcome lines ("ep N: SUCCESS / fail"),
so every comparison is paired on the same episodes (same seed, same episode index).

  python scripts/summarize_eval.py                                  # logs/eval_tf10 (main)
  python scripts/summarize_eval.py --dirs logs/eval_tf10 logs/eval_tf10_full logs/eval_tf10_legacy --seeds 1 3 4

Prints
  1. success per task / arm / posture / condition, pooled over the seeds (k/n, %, Wilson 95% CI), per-seed values
  2. paired McNemar (exact, two-sided) for:  none vs head (main);  head project vs head full;  task-free vs legacy
  3. failure causes per task / arm (main, posture none)
"""
import argparse
import glob
import math
import os
import re
from collections import Counter, defaultdict

EP = re.compile(r"^\s*ep\s*(\d+):\s*(SUCCESS|fail)")
CAUSES = re.compile(r"causes (\{.*\})")
NAME = re.compile(r"(pp|drawer)_(.+)_(none|head)_s(\d+)\.log$")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar(b, c):
    """exact two-sided p for discordant pairs b (only A ok), c (only B ok)"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def read(path):
    out, causes = {}, None
    for line in open(path, errors="ignore"):
        m = EP.match(line)
        if m:
            out[int(m.group(1))] = m.group(2) == "SUCCESS"
        m = CAUSES.search(line)
        if m:
            try:
                causes = eval(m.group(1), {"__builtins__": {}})
            except Exception:
                pass
    return out, causes


def load(d, seeds):
    R = {}
    for f in glob.glob(os.path.join(d, "*.log")):
        m = NAME.search(os.path.basename(f))
        if not m or int(m.group(4)) not in seeds:
            continue
        eps, causes = read(f)
        if eps:
            R[(m.group(1), m.group(2), m.group(3), int(m.group(4)))] = (eps, causes)
    return R


def pooled(R, task, arm, post, seeds):
    k = n = 0; per = []
    for s in seeds:
        if (task, arm, post, s) in R:
            e = R[(task, arm, post, s)][0]
            k += sum(e.values()); n += len(e); per.append(f"{100 * sum(e.values()) / len(e):.0f}")
        else:
            per.append("-")
    return k, n, per


def paired(RA, ka, RB, kb, task, arm, seeds):
    b = c = both = n = 0
    for s in seeds:
        A, B = RA.get((task, arm, ka, s)), RB.get((task, arm, kb, s))
        if not A or not B:
            continue
        for ep in set(A[0]) & set(B[0]):
            a, bb = A[0][ep], B[0][ep]
            n += 1; both += a and bb; b += a and not bb; c += bb and not a
    return b, c, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["logs/eval_tf10"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 3, 4])
    ap.add_argument("--main", default="", help="directory name of the main run (default: the first of --dirs)")
    a = ap.parse_args()
    data = {os.path.basename(d.rstrip("/")): load(d, a.seeds) for d in a.dirs}
    tasks = ["pp", "drawer"]; arms = ["fr3", "ur5e_menagerie", "kuka_iiwa14"]
    print(f"seeds {a.seeds}; strict success (10 mm + yaw < 10 deg); pooled k/n, %, Wilson 95% CI, per seed\n")
    print("1. success")
    for name, R in data.items():
        for t in tasks:
            for arm in arms:
                for post in ("none", "head"):
                    k, n, per = pooled(R, t, arm, post, a.seeds)
                    if n:
                        lo, hi = wilson(k, n)
                        print(f"  {name:18s} {t:6s} {arm:15s} {post:4s}  {k:3d}/{n:3d} = {100 * k / n:5.1f}%  "
                              f"[{lo:4.0f}-{hi:3.0f}]   per seed {' / '.join(per)}")
    print("\n2. paired McNemar (exact): A-only vs B-only successes, p")
    names = list(data)
    mname = a.main or names[0]
    main_ = data[mname]
    print(f"   (main = {mname})")
    tests = [(f"none vs head ({mname})", main_, "none", main_, "head")]
    for other in names:                                     # main vs every other run, same posture, same episodes
        if other != mname and other not in ("eval_tf10_full", "eval_tf10_legacy"):
            for post in ("none", "head"):
                tests.append((f"{mname} vs {other} ({post})", main_, post, data[other], post))
    if "eval_tf10_full" in data:
        tests.append(("head project vs head full", main_, "head", data["eval_tf10_full"], "head"))
    if "eval_tf10_legacy" in data:
        tests.append(("task-free vs legacy (none)", main_, "none", data["eval_tf10_legacy"], "none"))
    for label, RA, ka, RB, kb in tests:
        for t in tasks:
            for arm in arms:
                b, c, n = paired(RA, ka, RB, kb, t, arm, a.seeds)
                if n:
                    print(f"  {label:34s} {t:6s} {arm:15s}  n={n:3d}  A-only {b:2d}  B-only {c:2d}  p={mcnemar(b, c):.3f}")
    print(f"\n3. failure causes (posture none, pooled)")
    for name, R in data.items():
        for t in tasks:
            for arm in arms:
                cc = Counter()
                for s in a.seeds:
                    x = R.get((t, arm, "none", s))
                    if x and x[1]:
                        cc.update({k: v for k, v in x[1].items() if k != "ok"})
                if cc:
                    print(f"  {name:18s} {t:6s} {arm:15s} " + ", ".join(f"{k} {v}" for k, v in cc.most_common()))


if __name__ == "__main__":
    main()
