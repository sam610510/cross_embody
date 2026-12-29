"""Projected posture comparison on the KUKA iiwa14 model: the projector has rank 1 (one self-motion); a hint with
parts this arm cannot produce (other bend angle, other u_W, tiny sigma_W as the learned head gives) is followed in the
reachable part only (project), while the full comparison keeps fighting the unreachable part.
run: MENAGERIE=<path to mujoco_menagerie> python tests/test_posture_project.py"""
import sys, os, math, numpy as np, torch, pytorch_kinematics as pk
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MENAG = os.environ.get('MENAGERIE', os.path.expanduser('~/mujoco_menagerie'))
from fk_encoder.fk_encoder import _patch_pk_mjcf; _patch_pk_mjcf()
from decision_core.generic_control import GenericControl

import mujoco
m = mujoco.MjModel.from_xml_path(os.path.join(MENAG, 'kuka_iiwa_14/iiwa14.xml'))

class Enc:
    def __init__(s):
        os.chdir(os.path.join(MENAG, 'kuka_iiwa_14'))
        s.chain = pk.build_chain_from_mjcf(open('iiwa14.xml').read()).to(dtype=torch.float32)
        s.dtype, s.arm_dof, s.base_R = torch.float32, 7, torch.eye(3)
    def _full_q(s, q): return q
    def _key_frames(s, q):
        r = s.chain.forward_kinematics(q)
        M = r["link7"].get_matrix()
        pos = {"shoulder": r["link2"].get_matrix()[:, :3, 3], "elbow": r["link4"].get_matrix()[:, :3, 3],
               "wrist": r["link6"].get_matrix()[:, :3, 3], "ee": M[:, :3, 3] + 0.15 * M[:, :3, 2]}
        return pos, torch.cat([M[:, :3, 0], M[:, :3, 1]], 1)
enc = Enc(); lim = m.jnt_range[:7].copy()
q0 = torch.tensor([0.1, 0.6, 0.0, -1.3, 0.0, 0.9, 0.0])
res = {}
for cmp in ("project", "full"):
    gc = GenericControl(enc, lim, None, None, post_cmp=cmp, iters=30)
    T, r6, uE, uW, _ = gc.kin(q0[None])
    # reachable hint: the same TCP with the elbow swiveled by ~40 deg (found by the projector's null direction)
    tgt = dict(w=torch.ones(1, 6)); Pw = gc.null_projector(q0[None], tgt)
    print(cmp, "projector rank", None if Pw is None else int(torch.linalg.matrix_rank(Pw)))
    qa = q0.clone()
    eye = torch.eye(7); f = lambda q: torch.cat([gc.kin(q[None])[0][0], 0.3*gc.kin(q[None])[1][0]])
    for _ in range(40):                                   # walk along the null space
        J = torch.stack([(f(qa + 1e-4*eye[i]) - f(qa)) / 1e-4 for i in range(7)], 1)
        n = torch.linalg.svd(J).Vh[-1]; qa = qa + 0.05 * n
        J = torch.stack([(f(qa + 1e-4*eye[i]) - f(qa)) / 1e-4 for i in range(7)], 1)
        qa = qa + torch.linalg.pinv(J) @ (torch.cat([T[0], 0.3*r6[0]]) - f(qa))
    _, _, uEa, uWa, _ = gc.kin(qa[None])
    sw = math.degrees(math.acos(float((GenericControl.side(uE, uW)[0] @ GenericControl.side(uEa, uWa)[0]).clamp(-1, 1))))
    # UNREACHABLE part: bend the hint's elbow direction by 20 deg inside the S-E-W plane (another arm's link lengths)
    ax = torch.linalg.cross(uWa[0], uEa[0]); ax = ax / ax.norm(); a = math.radians(20)
    uEb = uEa[0]*math.cos(a) + torch.linalg.cross(ax, uEa[0])*math.sin(a) + ax*(ax@uEa[0])*(1-math.cos(a))
    bx = torch.linalg.cross(uWa[0], torch.tensor([0., 0., 1.])); bx = bx / bx.norm(); b = math.radians(10)
    uWb = uWa[0]*math.cos(b) + torch.linalg.cross(bx, uWa[0])*math.sin(b) + bx*(bx@uWa[0])*(1-math.cos(b))
    post = dict(uE=uEb, uW=uWb, sE=0.005, sW=0.0005)      # like the learned head: sigma_W much smaller
    q = q0.clone()
    for _ in range(10):
        q = gc.solve(q, T[0], r6[0], post)
    L = gc.last
    _, _, uEq, uWq, _ = gc.kin(q[None])
    sw_arm = math.degrees(math.acos(float((GenericControl.side(uEq, uWq)[0] @ GenericControl.side(uEb[None], uWq)[0]).clamp(-1, 1))))
    L["swivel_arm"] = sw_arm
    res[cmp] = L
    print(f"  hint swivel offset {sw:.0f} deg (+20 deg bend, +10 deg u_W: both unreachable) -> after solve: TCP {L['pos_mm']:.2f} mm, "
          f"elbow side vs hint about the ARM's S-W axis {L['swivel_arm']:.1f} deg, cost {L['cost']:.3g}")
assert res["project"]["swivel_arm"] < 2 and res["project"]["pos_mm"] < 1, res
print("OK")
