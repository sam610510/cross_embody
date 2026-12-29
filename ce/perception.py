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
                 single_gate: Optional[float] = None, single_min_conf: Optional[float] = None):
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
        self.reset()

    def reset(self):
        self.last = [None] * self.N           # last estimate per object
        self.age = [0] * self.N               # steps since that estimate was made
        self.yaw_last = None
        if self.prior is not None:
            self.prior.reset()

    # ------------------------------------------------------------------ one object
    def _locate(self, k, uv2, c2, cams, ctx):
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
        """det: encoder output of this step; cams: calibrated cameras. closed / tcp are only read by the legacy
        prior (the task-free path does not use them)."""
        cams_t = [c.tuple() if isinstance(c, Camera) else c for c in cams]
        ctx = dict(closed=closed, tcp=None if tcp is None else np.asarray(tcp, float))
        if self.prior is not None:
            self.prior.begin(self.last, ctx)
        xyz = np.zeros((self.N, 3)); vis = np.zeros(self.N, np.float32); mode = []
        for k in range(self.N):
            q, info = self._locate(k, det.uv[:, k], det.conf[:, k], cams_t, ctx)
            if q is not None and np.all(np.isfinite(q)):
                self.last[k] = np.asarray(q, float); self.age[k] = 0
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
