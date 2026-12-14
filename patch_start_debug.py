"""Adds a reason count to NewArm.start(): when no start pose is found it prints why the 24 IK tries were rejected.
   python patch_start_debug.py   (run in ~/cross_embody; makes decision_core/new_arm.py.bak)"""
import shutil
p = "decision_core/new_arm.py"
s = open(p).read()
rep = [
("""        for s_ in range(0 if best is not None else 24):
            qs = self.seed0""",
"""        why = dict(limits=0, tcp_err=0, elbow_down=0, table=0, ok=0); errs = []; ups = []; clr = []
        for s_ in range(0 if best is not None else 24):
            qs = self.seed0"""),
("""                continue                                       # start pose beyond the joint limits
            if (self.enc_u.forward(qu)[0, :3] - f0[0, :3]).norm().item() < 0.003:""",
"""                why["limits"] += 1; continue                   # start pose beyond the joint limits
            e_ = (self.enc_u.forward(qu)[0, :3] - f0[0, :3]).norm().item(); errs.append(e_ * 1000)
            if e_ >= 0.003:
                why["tcp_err"] += 1
            if e_ < 0.003:"""),
("""                if up > 0.02 and clear > 0.05 and (best is None or up > best[1]):""",
"""                ups.append(up * 1000); clr.append(clear * 1000)
                why["elbow_down"] += int(up <= 0.02); why["table"] += int(clear <= 0.05); why["ok"] += int(up > 0.02 and clear > 0.05)
                if up > 0.02 and clear > 0.05 and (best is None or up > best[1]):"""),
("""        d.qpos[:] = qsave
        if best is None:
            return None""",
"""        d.qpos[:] = qsave
        if best is None:
            f_ = lambda v: f"min {min(v):.0f} median {sorted(v)[len(v) // 2]:.0f} max {max(v):.0f}" if v else "-"
            print(f"      [start] no pose: rejected {why} | TCP err mm {f_(errs)} | elbow above line mm {f_(ups)} | "
                  f"lowest link z mm {f_(clr)} | FR3 start TCP {np.round(f0[0, :3].cpu().numpy(), 3)}", flush=True)
            return None"""),
]
for a, b in rep:
    assert s.count(a) == 1, "pattern not found (new_arm.py differs from the expected version):\n" + a
    s = s.replace(a, b)
shutil.copy(p, p + ".bak"); open(p, "w").write(s); print("patched", p, "(backup .bak)")