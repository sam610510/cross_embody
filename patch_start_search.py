"""Start-pose search, arm-agnostic second pass (run AFTER patch_start_debug.py, in ~/cross_embody).
The first 24 IK tries are unchanged (60 iterations from the arm's home pose + 0.5 rad noise), so arms that already
found a start pose (FR3 twins on UR5e / KUKA) get exactly the same pose. Only when all 24 fail, 24 more tries run with
300 iterations from seeds spread over the whole joint range."""
import shutil
p = "decision_core/new_arm.py"
s = open(p).read()
a = """        for s_ in range(0 if best is not None else 24):
            qs = self.seed0 + (0 if s_ == 0 else 0.5 * torch.randn_like(self.seed0))
            qu = self._ik(qs, f0[:, :3], f0[:, 3:9], iters=60)"""
b = """        for s_ in range(0 if best is not None else 48):
            if s_ == 24 and best is not None:
                break                                          # first pass found one: identical to the old search
            if s_ < 24:
                qs = self.seed0 + (0 if s_ == 0 else 0.5 * torch.randn_like(self.seed0))
            else:                                              # second pass: seeds over the whole range, longer IK
                lo_, hi_ = self.lim_t[:, 0].clamp(-np.pi, np.pi), self.lim_t[:, 1].clamp(-np.pi, np.pi)
                qs = (lo_ + (hi_ - lo_) * torch.rand_like(self.seed0)) if s_ > 24 else self.seed0.clone()
            qu = self._ik(qs, f0[:, :3], f0[:, 3:9], iters=60 if s_ < 24 else 300)"""
assert s.count(a) == 1, "pattern not found -- run patch_start_debug.py first / new_arm.py differs"
shutil.copy(p, p + ".bak2"); open(p, "w").write(s.replace(a, b)); print("patched", p, "(backup .bak2)")