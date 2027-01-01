"""
Perception: camera images -> object set (positions in the base frame + visibility + per-object extras).

TASK-FREE. The same rules for every object, every task and every arm:
  1. image encoder -> per camera and object slot: keypoint, confidence (heatmap mass), visibility gate, yaw vector
  2. two usable views       -> free triangulation (no plane, no scene geometry); a jump of more than max_jump from
                               the object's own last estimate is treated as a disagreement (keep the better view)
     one usable view        -> the point on that view's ray closest to the object's own last estimate, if the ray
                               passes within max_jump of it (else the view is rejected and the estimate held)
     no usable view         -> hold the last estimate, visibility 0
     seen again after being hidden -> two consistent views are accepted without the jump test (it may have moved)
  3. yaw: confidence-weighted mean of the (cos 4psi, sin 4psi) vectors of the usable views
FILTERED variant (filt="kf", the journal model): one Kalman filter per object, same for every object --
  state            3D position, covariance P; constant-position model with process noise q per step
  measurement      each usable view is a RAY: it constrains the 2 directions perpendicular to it, with noise
                   sigma_px(conf) * range / focal  (sigma_px(conf) calibrated on TRAINING data, scripts/calib_conf.py)
  informative      a view whose 3D noise exceeds q (it tells less than one step of motion) is not used
  gate             a view whose innovation is outside the 99.7 % ellipse (chi2, 2 dof) is rejected; P keeps growing
                   by q^2 per step, so a moved object is re-acquired once its uncertainty covers the new position
  start            first two informative views that agree (reprojection <= max_px) -> triangulated, P from their noise
  q                99th percentile of the object speed per step in the training data (scripts/calib_conf.py)
  attach=True      a GRASPED object moves with the hand: when the gripper closes, every object whose estimate is within
                   attach_r of the TCP is attached; while closed, its prediction step moves it by the TCP displacement
                   (the robot's own proprioception) instead of assuming it stays. Views still correct it (same gate,
                   same two-view rule); with no update the moved estimate is reported as mode "attached", visibility 0.
                   Same rule for every object (cube, handle, ...); attach_r = half the gripper opening the core uses.
                   DETACH: attachment is only a hypothesis. If two informative views both reject the moved estimate
                   (both outside the gate) and agree with each other, the object is not in the hand (it slipped or was
                   never grasped): it is detached and re-triangulated from those two views.
  filt="kf2"       an estimate moves only when TWO informative views agree (both pass the gate): one view cannot
                   reveal its own bias (no second ray to cross-check), so it never moves an estimate; the estimate is
                   held and its uncertainty grows until two views confirm a position again
There is no table height, no drawer, no "object in the hand" rule: when an object is hidden, the core sees
visibility 0 and its own TCP history and has to learn what happens (e.g. a grasped object moves with the hand).

The SAME class makes the training tokens (offline, from recorded detections) and runs at evaluation, so the core
never sees tokens from two different code paths.

`prior` (optional) is a hook for ce/legacy_prior.py, used ONLY to check that the packaged code reproduces the old
results. It is not part of the model.
"""
from typing import List, Optional

import numpy as np

from ce.datatypes import Camera, Detections, ObjectSet
from vision.triangulate import closest_on_ray, ray, triangulate

YAW_OK = 0.7          # |mean yaw vector| above this: the views agree (within ~45 deg in 4psi, ~11 deg in psi)


class Perception:
    def __init__(self, names: List[str], n_cams: int = 2, min_conf: float = 0.3, max_px: float = 8.0,
                 max_jump: float = 0.03, yaw_slot: Optional[str] = None, prior=None, single: str = "ray",
                 single_gate: Optional[float] = None, single_min_conf: Optional[float] = None,
                 filt: str = "none", calib: Optional[str] = None, attach: bool = False, attach_r: float = 0.04):
        """single: what one usable view does -- "ray" (point on its ray closest to the last estimate, if the ray
        passes within single_gate of it) or "hold" (no update: only two consistent views move an estimate)"""
        self.names = list(names)
        self.N, self.V = len(self.names), n_cams
        self.min_conf, self.max_px, self.max_jump = min_conf, max_px, max_jump
        self.yaw_k = self.names.index(yaw_slot) if yaw_slot in self.names else None
        self.prior = prior
        self.single = single
        self.single_gate = max_jump if single_gate is None else single_gate
        self.single_min_conf = min_conf if single_min_conf is None else single_min_conf
        self.filt = filt
        self.attach, self.attach_r = bool(attach), float(attach_r)
        if self.attach and filt not in ("kf", "kf2"):
            raise ValueError("attach needs filt kf / kf2")
        if filt in ("kf", "kf2"):
            import json, os
            path = calib or os.path.join(os.path.dirname(os.path.abspath(__file__)), "conf_calib.json")
            cal = json.load(open(path))
            sig = list(cal["sigma_px"]["all"])
            for i in range(len(sig)):                              # empty bins: nearest calibrated one
                if sig[i] is None:
                    js = [j for j in range(len(sig)) if sig[j] is not None]
                    sig[i] = sig[min(js, key=lambda j: abs(j - i))]
            self._edges, self._sig = np.asarray(cal["edges"], float), np.asarray(sig, float)
            self.q = float(cal["speed_mm_per_step"]["99"]) / 1000.0
            self.gate2 = 11.83                                     # chi2(2 dof), 99.73 %
        elif filt != "none":
            raise ValueError(filt)
        self.reset()

    def sigma_px(self, c):
        """calibrated per-view keypoint error [px] at confidence c (training data)"""
        i = int(np.clip(np.searchsorted(self._edges, c, side="right") - 1, 0, len(self._sig) - 1))
        return float(self._sig[i])

    def reset(self):
        self.last = [None] * self.N           # last estimate per object
        self.age = [0] * self.N               # steps since that estimate was made
        self.yaw_last = None
        self.P = [None] * self.N               # filt="kf": covariance per object
        self.attached = [False] * self.N       # attach: object held by the gripper
        self.n_detach = 0                      # attach: how often two views overruled the attachment
        self._tcp_prev, self._closed_prev, self._dtcp = None, False, np.zeros(3)
        if self.prior is not None:
            self.prior.reset()

    # ------------------------------------------------------------------ one object
    def _locate_kf(self, k, uv2, c2, cams):
        use = [i for i in range(self.V) if c2[i] >= self.min_conf and np.all(np.isfinite(uv2[i]))]
        use.sort(key=lambda i: -c2[i])
        x = self.last[k]
        if x is None or self.P[k] is None:                         # start: two informative views that agree
            if len(use) < 2:
                return None, {"views": [], "err": None, "mode": "none"}
            q_, info = triangulate(uv2, c2, cams, min_w=self.min_conf, max_px=self.max_px)
            if q_ is None or len(info["views"]) < 2:
                return None, {"views": [], "err": None, "mode": "none"}
            s3 = [self._sigma3(q_, uv2[i], c2[i], cams[i]) for i in info["views"]]
            if max(s3) > self.q:
                return None, {"views": [], "err": None, "mode": "none"}
            self.P[k] = np.eye(3) * max(s3) ** 2
            return q_, info
        x0 = np.array(x, float) + (self._dtcp if self.attached[k] else 0.0)   # attached: moves with the hand
        P0 = self.P[k] + np.eye(3) * self.q ** 2
        x, P = x0.copy(), P0.copy()
        acc, rej = [], 0
        for i in use:
            o, d = ray(uv2[i], *cams[i])
            s3 = self._sigma3(x, uv2[i], c2[i], cams[i])
            if s3 is None or s3 > self.q:                          # not informative (or behind the camera)
                continue
            a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0]); a /= np.linalg.norm(a)
            B = np.stack([a, np.cross(d, a)])                      # 2x3, perpendicular to the ray
            nu = B @ (o - x)
            S = B @ P @ B.T + np.eye(2) * s3 ** 2
            if float(nu @ np.linalg.solve(S, nu)) > self.gate2:
                rej += 1
                continue
            G = P @ B.T @ np.linalg.inv(S)
            x = x + G @ nu; P = (np.eye(3) - G @ B) @ P; P = 0.5 * (P + P.T)
            acc.append(i)
        if self.attached[k] and rej >= 2 and not acc:             # two cameras agree it is NOT in the hand
            q_, info = triangulate(uv2, c2, cams, min_w=self.min_conf, max_px=self.max_px)
            if q_ is not None and len(info["views"]) >= 2:
                s3 = [self._sigma3(q_, uv2[i], c2[i], cams[i]) for i in info["views"]]
                if all(v is not None and v <= self.q for v in s3):
                    self.attached[k] = False; self.n_detach += 1
                    self.P[k] = np.eye(3) * max(s3) ** 2
                    return q_, {"views": info["views"], "err": None, "mode": "triangulated"}
        if self.filt == "kf2" and len(acc) < 2:                   # not confirmed by two views: no update
            x, P, rej, acc = x0, P0, rej + len(acc), []
        self.P[k] = P
        if acc:
            return x, {"views": acc, "err": None, "mode": "triangulated" if len(acc) >= 2 else "prior"}
        if self.attached[k]:                                       # moved with the hand, no camera confirmation
            return x, {"views": [], "err": None, "mode": "attached"}
        self.last[k] = x                                           # unchanged position, grown covariance
        return None, {"views": [], "err": None, "mode": "rejected" if rej else "held"}

    def _sigma3(self, x, uv, c, cam):
        """3D noise [m] of one view's ray near x: calibrated pixel noise * range / focal length"""
        o, d = ray(uv, *cam)
        r = float(np.dot(np.asarray(x) - o, d))
        if r <= 0:
            return None
        return self.sigma_px(c) * r / float(cam[0][0, 0])

    def _locate(self, k, uv2, c2, cams, ctx):
        if self.filt in ("kf", "kf2") and self.prior is None:
            return self._locate_kf(k, uv2, c2, cams)
        last = self.last[k]
        if self.prior is not None:                                    # legacy check only
            plane, pr = self.prior.plane_and_prior(self.names[k], uv2, c2, cams, last, ctx)
            return triangulate(uv2, c2, cams, plane_z=plane, min_w=self.min_conf, max_px=self.max_px, prior=pr,
                               max_jump=self.max_jump)
        if last is not None and self.age[k] > 0:
            # re-acquire: the object was not seen last step and may have moved meanwhile -> two consistent views
            # are accepted without the jump test against the stale estimate
            q, info = triangulate(uv2, c2, cams, min_w=self.min_conf, max_px=self.max_px)
            if q is not None and len(info["views"]) >= 2 and np.max(info["err"]) <= self.max_px:
                return q, info
        q, info = triangulate(uv2, c2, cams, min_w=self.min_conf, max_px=self.max_px, prior=last,
                              max_jump=self.max_jump)
        if q is not None and info["mode"] == "prior" and (
                self.single == "hold" or np.linalg.norm(q - last) > self.single_gate
                or c2[info["views"][0]] < self.single_min_conf):
            # one view whose ray passes far from the object's last estimate: inconsistent (a wrong detection, or the
            # object moved while only one camera sees it) -> not used; the estimate is held until it is confirmed
            return None, {"views": [], "err": None, "mode": "rejected"}
        return q, info

    # ------------------------------------------------------------------ one step
    def __call__(self, det: Detections, cams: List[Camera], closed: bool = False, tcp=None) -> ObjectSet:
        """det: encoder output of this step; cams: calibrated cameras. closed / tcp: gripper state and TCP position
        (the robot's own proprioception) -- read by attach=True and by the legacy prior."""
        cams_t = [c.tuple() if isinstance(c, Camera) else c for c in cams]
        ctx = dict(closed=closed, tcp=None if tcp is None else np.asarray(tcp, float))
        if self.attach:
            t_ = ctx["tcp"]
            if t_ is None or not closed:
                self.attached = [False] * self.N
            elif not self._closed_prev:                            # gripper just closed: what is in the hand
                self.attached = [self.last[k] is not None and float(np.linalg.norm(self.last[k] - t_)) < self.attach_r
                                 for k in range(self.N)]
            self._dtcp = (t_ - self._tcp_prev) if (t_ is not None and self._tcp_prev is not None) else np.zeros(3)
            self._tcp_prev, self._closed_prev = t_, bool(closed)
        if self.prior is not None:
            self.prior.begin(self.last, ctx)
        xyz = np.zeros((self.N, 3)); vis = np.zeros(self.N, np.float32); mode = []
        for k in range(self.N):
            q, info = self._locate(k, det.uv[:, k], det.conf[:, k], cams_t, ctx)
            if q is not None and np.all(np.isfinite(q)):
                self.last[k] = np.asarray(q, float)
                if info["mode"] == "attached":                     # position from the hand, not from a camera
                    self.age[k] += 1
                else:
                    self.age[k] = 0
                vis[k] = len(info["views"]) / float(self.V)
                mode.append(info["mode"])
            else:
                self.age[k] += 1
                mode.append("rejected" if info.get("mode") == "rejected" else
                            "held" if self.last[k] is not None else "none")
            xyz[k] = self.last[k] if self.last[k] is not None else np.nan
        if self.prior is not None:
            self.prior.end(self.last, ctx)
        extra = np.zeros((self.N, 0), np.float32)
        if self.yaw_k is not None and det.yaw is not None:
            k = self.yaw_k
            w = np.where(det.conf[:, k] >= self.min_conf, det.conf[:, k], 0.0)
            ok = 0
            if w.sum() > 0:
                v = (w[:, None] * det.yaw[:, k]).sum(0) / w.sum()
                if np.linalg.norm(v) > YAW_OK:
                    self.yaw_last, ok = float(np.arctan2(v[1], v[0]) / 4), 1
            extra = np.zeros((self.N, 3), np.float32)
            if self.yaw_last is not None:
                extra[k] = [np.cos(4 * self.yaw_last), np.sin(4 * self.yaw_last), ok]
        return ObjectSet(xyz=xyz, vis=vis, extra=extra, names=self.names, mode=mode)

    # ------------------------------------------------------------------ offline (training tokens)
    def run_episode(self, uv, conf, cams, yaw=None, closed=None, tcp=None):
        """uv (F, V, N, 2), conf (F, V, N), yaw (F, V, N, 2) or None, cams: list of V cameras (fixed per episode)
        -> xyz (F, N, 3) (nan before the first sighting), vis (F, N), extra (F, N, E), modes"""
        F = uv.shape[0]
        self.reset()
        out_xyz, out_vis, out_ex, modes = [], [], [], []
        for i in range(F):
            o = self(Detections(uv[i], conf[i], None if yaw is None else yaw[i]), cams,
                     closed=bool(closed[i]) if closed is not None else False,
                     tcp=None if tcp is None else tcp[i])
            out_xyz.append(o.xyz); out_vis.append(o.vis); out_ex.append(o.extra); modes.append(o.mode)
        return np.stack(out_xyz), np.stack(out_vis), np.stack(out_ex), modes


class ImageEncoder:
    """wraps vision.ObjectEncoder: list of RGB images -> Detections (pixels of the ORIGINAL image size)"""

    def __init__(self, path, device="cpu", vis_gate=0.5):
        import sys, os
        import torch
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(here, "vision"))
        from object_latent import load_any_encoder
        from kp_conf import heatmap_conf
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.names = list(ck.get("objs", ("cube", "tape"))); del ck
        self.enc, self.in_hw, _ = load_any_encoder(path, device)
        self.dev, self.vis_gate, self._conf = torch.device(device), vis_gate, heatmap_conf

    def __call__(self, images) -> Detections:
        import torch
        import torch.nn.functional as F
        H, W = images[0].shape[:2]
        x = torch.from_numpy(np.stack(images)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        if tuple(x.shape[-2:]) != tuple(self.in_hw):
            x = F.interpolate(x, size=tuple(self.in_hw), mode="bilinear", align_corners=False)
        with torch.no_grad(), torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            o = self.enc(x)
        uv = (o["uv"].float() / torch.tensor([self.in_hw[1], self.in_hw[0]], device=self.dev)).cpu().numpy() * [W, H]
        conf = self._conf(o["prob"]).cpu().numpy()
        if "vis_logit" in o and self.vis_gate > 0:
            conf = np.where(torch.sigmoid(o["vis_logit"].float()).cpu().numpy() >= self.vis_gate, conf, 0.0)
        yaw = o["yaw"].float().cpu().numpy() if "yaw" in o else None
        return Detections(uv=uv, conf=conf, yaw=yaw)
