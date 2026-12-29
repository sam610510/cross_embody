"""
LEGACY task priors -- NOT part of the model. Used only by tests/check_perception_legacy.py to show that the packaged
Perception reproduces the old token generator (vision/render_encode_2cam.py tri()) on recorded detections. Delete
together with the old scripts.

Old rules (per object NAME, i.e. task knowledge):
  cube   in the hand (gripper closed and the last estimate < 4 cm from the TCP): no plane, last estimate as prior;
         else plane = drawer floor if the most confident view's ray lands inside the (estimated) drawer, else the table
  tape   plane = table top
  handle plane = fixed handle height, last handle estimate as prior; the drawer opening is estimated from the handle
"""
import numpy as np

from vision.triangulate import ray


class LegacyPrior:
    def __init__(self, names, table_z, half, drawer=None, handle_z=None):
        """drawer: dict as build_scene.DRAWER (origin, R, bottom_z, in_x, in_y, handle, travel) or None"""
        self.names, self.table_z, self.half = list(names), float(table_z), float(half)
        self.DR, self.handle_z = drawer, handle_z
        if drawer is not None:
            self.floor_z = float(drawer["origin"][2] + drawer["bottom_z"]) + self.half
            self.hx_loc = float(drawer["handle"][0])
        self.reset()

    def reset(self):
        self.op_est = 0.0
        self.in_hand = False

    def _loc(self, p):
        return self.DR["R"].T @ (np.asarray(p, float) - self.DR["origin"])

    def _in_drawer(self, p):
        l = self._loc(p)
        return (self.DR["in_x"][0] - self.op_est - 0.01 <= l[0] <= self.DR["in_x"][1] - self.op_est + 0.01
                and abs(l[1]) <= self.DR["in_y"] + 0.01)

    def begin(self, last, ctx):
        """decided once per step from the state BEFORE this step's estimates (as tri() did)"""
        ic = self.names.index("cube") if "cube" in self.names else None
        prior = last[ic] if ic is not None else None
        fin = prior is not None and np.all(np.isfinite(prior))
        tcp = ctx["tcp"]
        self.in_hand = bool(ctx["closed"]) and fin and (tcp is None or np.linalg.norm(np.asarray(prior) - tcp) < 0.04)

    def end(self, last, ctx):
        if self.DR is not None and "handle" in self.names:
            h = last[self.names.index("handle")]
            if h is not None and np.all(np.isfinite(h)):
                self.op_est = float(np.clip(self.hx_loc - self._loc(h)[0], 0.0, self.DR["travel"]))

    def plane_and_prior(self, name, uv2, c2, cams, last, ctx):
        if name == "cube":
            if self.in_hand:
                return None, last
            if self.DR is None:
                return self.table_z + self.half, None
            v = int(np.argmax(c2))
            o, d = ray(uv2[v], *cams[v])
            if abs(d[2]) > 1e-6:
                p = o + (self.floor_z - o[2]) / d[2] * d
                if self._in_drawer(p):
                    return self.floor_z, None
            return self.table_z + self.half, None
        if name == "tape":
            return self.table_z, None
        if name == "handle":
            fin = last is not None and np.all(np.isfinite(last))
            return (self.handle_z if self.DR is not None else None), (last if fin else None)
        return None, last
