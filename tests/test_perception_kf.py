"""
Synthetic check of Perception(filt="kf") -- no simulator, no encoder.
  1. static object, partly hidden for 60 steps: both views give a BIASED keypoint (6 cm on the table) with low
     confidence -> the old estimator follows it, the filter must not
  2. moving object (2 cm/step... below q) seen with high confidence -> the filter must track it (lag < 1 cm)
  3. object moved 15 cm while hidden for 40 steps -> re-acquired after it is seen again
  4. one confident wrong view (100 px off) -> gated
  python tests/test_perception_kf.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ce  # noqa: E402,F401
from ce.datatypes import Detections  # noqa: E402
from ce.perception import Perception  # noqa: E402
from vision.triangulate import project  # noqa: E402


def look_at(pos, target):
    z = np.asarray(pos) - target; z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.column_stack([x, y, z])


W, H, fovy = 960, 540, 42.0
f = 0.5 * H / np.tan(np.radians(fovy) / 2)
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
C0 = np.array([0.475, 0.025, 0.0])
CAMS = [(K, np.array([0.85, 0.65, 0.50]), look_at([0.85, 0.65, 0.50], C0)),
        (K, np.array([0.85, -0.65, 0.50]), look_at([0.85, -0.65, 0.50], C0))]
CAL = {"edges": [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.01],
       "sigma_px": {"all": [91.6, 60.2, 55.5, 51.4, 47.8, 32.7, 2.6, 0.5, 3.0, 4.4]},
       "speed_mm_per_step": {"99": 8.31}}
rng = np.random.default_rng(0)


def det(p, conf, bias=None, noise=0.3):
    uv = np.stack([project(p, *c)[0] for c in CAMS]) + rng.normal(0, noise, (2, 2))
    if bias is not None:
        uv = np.stack([project(p + bias, *c)[0] for c in CAMS])
    return uv[:, None, :], np.array(conf, float)[:, None]


def run(per, seq):
    per.reset(); out = []
    for uv, c in seq:
        out.append(per(Detections(uv, c), CAMS).xyz[0].copy())
    return np.array(out)


def main():
    path = os.path.join(tempfile.mkdtemp(), "cal.json"); json.dump(CAL, open(path, "w"))
    kf = Perception(["o"], 2, 0.3, filt="kf", calib=path); old = Perception(["o"], 2, 0.3)
    ok = True
    # 1 static, biased low-confidence views
    p = C0.copy()
    seq = [det(p, [0.82, 0.82]) for _ in range(20)] + [det(p, [0.6, 0.62], bias=np.array([0.06, 0, 0]))
                                                         for _ in range(60)] + [det(p, [0.82, 0.82]) for _ in range(5)]
    for name, per in (("old", old), ("kf", kf)):
        e = np.linalg.norm(run(per, seq) - p, axis=1) * 1000
        print(f"1 static, biased low-conf views: {name:3s} max err {e.max():5.1f} mm")
    e = np.linalg.norm(run(kf, seq) - p, axis=1) * 1000; ok &= e.max() < 10
    # 2 moving at 6 mm/step, high confidence
    P = [C0 + np.array([0.006 * t, 0.003 * t, 0.002 * t]) for t in range(60)]
    e = np.linalg.norm(run(kf, [det(q, [0.83, 0.81]) for q in P]) - np.array(P), axis=1)[5:] * 1000
    print(f"2 moving 6.7 mm/step:            kf  max lag {e.max():5.1f} mm"); ok &= e.max() < 10
    # 3 moved while hidden
    p2 = C0 + np.array([0.15, 0.0, 0.0])
    seq = [det(C0, [0.82, 0.82]) for _ in range(10)] + [det(C0, [0.0, 0.0]) for _ in range(40)] + \
          [det(p2, [0.82, 0.82]) for _ in range(30)]
    x = run(kf, seq); e = np.linalg.norm(x[-10:] - p2, axis=1) * 1000
    first = next((t for t in range(50, 80) if np.linalg.norm(x[t] - p2) < 0.01), None)
    print(f"3 moved 15 cm while hidden 40 steps: re-acquired at step {first}, final err {e.max():5.1f} mm")
    ok &= first is not None and e.max() < 5
    # 4 one confident wrong view
    seq = [det(C0, [0.82, 0.82]) for _ in range(20)]
    uv, c = det(C0, [0.82, 0.82]); uv[0, 0] += [100.0, 0.0]
    x = run(kf, seq + [(uv, c)] * 3)
    e = np.linalg.norm(x[-1] - C0) * 1000
    print(f"4 one view 100 px off (3 steps):  kf  err {e:5.1f} mm"); ok &= e < 5
    # 5 ONE informative view, biased by 30 px for 50 steps (the other view's confidence too low to be used)
    seq = [det(C0, [0.82, 0.82]) for _ in range(20)]
    for _ in range(50):
        uv, c = det(C0, [0.78, 0.6]); uv[0, 0] += [30.0, 0.0]; seq.append((uv, c))
    kf2 = Perception(["o"], 2, 0.3, filt="kf2", calib=path)
    for name, per in (("kf", kf), ("kf2", kf2)):
        e = np.linalg.norm(run(per, seq) - C0, axis=1).max() * 1000
        print(f"5 one biased informative view:    {name:3s} max err {e:5.1f} mm")
    ok &= np.linalg.norm(run(kf2, seq) - C0, axis=1).max() < 0.005
    # 6 GRASPED object carried 15 cm while only ONE view has a usable detection (kf2 alone would hold it);
    #   a second object 20 cm away must not move
    def run2(per, seq):
        per.reset(); out = []
        for uv, c, cl, tcp in seq:
            out.append(per(Detections(uv, c), CAMS, closed=cl, tcp=tcp).xyz.copy())
        return np.array(out)
    off = np.array([0.004, -0.003, -0.012])                     # cube centre vs TCP in the hand
    other = C0 + np.array([0.0, -0.20, 0.0])
    seq, P_ = [], []
    for t in range(80):
        tcp = C0 - off + (np.array([0.0, 0.0, 0.0015 * (t - 20)]) + np.array([0.0015 * (t - 20), 0, 0]) if t >= 20 else 0)
        cube = tcp + off
        uv1, c1 = det(cube, [0.82, 0.82] if t < 20 else [0.82, 0.5])   # carried: camera B unusable
        uv2, c2 = det(other, [0.82, 0.82])
        seq.append((np.concatenate([uv1, uv2], 1), np.concatenate([c1, c2], 1), t >= 15, tcp)); P_.append((cube, other))
    for name, per in (("kf2", Perception(["a", "b"], 2, 0.3, filt="kf2", calib=path)),
                      ("kf2+attach", Perception(["a", "b"], 2, 0.3, filt="kf2", calib=path, attach=True))):
        X = run2(per, seq)
        ea = max(np.linalg.norm(X[t, 0] - P_[t][0]) for t in range(80)) * 1000
        eb = max(np.linalg.norm(X[t, 1] - P_[t][1]) for t in range(80)) * 1000
        print(f"6 carried, one usable view:       {name:10s} grasped max err {ea:5.1f} mm | other object {eb:4.1f} mm")
    ok &= ea < 5 and eb < 2
    # 7 grasped, carried, then SLIPS out at t=40 and lies on the table (both cameras see it); gripper stays closed
    seq, P_ = [], []
    for t in range(80):
        tcp = C0 - off + (np.array([0.002 * (t - 20), 0, 0.005 * (t - 20)]) if t >= 20 else 0)   # lifted 10 cm by t=40
        cube = tcp + off if t < 40 else drop
        if t == 39:
            drop = np.array([tcp[0] + off[0], tcp[1] + off[1], C0[2]])
            cube = tcp + off
        uv1, c1 = det(cube, [0.82, 0.82])                     # seen by both cameras the whole time (tight estimate)
        uv2, c2 = det(other, [0.82, 0.82])
        seq.append((np.concatenate([uv1, uv2], 1), np.concatenate([c1, c2], 1), t >= 15, tcp)); P_.append(cube.copy())
    per = Perception(["a", "b"], 2, 0.3, filt="kf2", calib=path, attach=True)
    X = run2(per, seq)
    rec = next((t for t in range(40, 80) if np.linalg.norm(X[t, 0] - P_[t]) < 0.005), None)
    ef = max(np.linalg.norm(X[t, 0] - P_[t]) for t in range(60, 80)) * 1000
    print(f"7 slipped out at t=40 (gripper still closed): detached {per.n_detach}x, back on the object at t={rec}, "
          f"err after t=60 {ef:4.1f} mm")
    ok &= per.n_detach >= 1 and rec is not None and rec <= 42 and ef < 5
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
