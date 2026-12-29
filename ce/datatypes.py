"""Data passed between the modules. Nothing here knows the task, the arm or the simulator."""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Camera:
    """pinhole camera in the MuJoCo convention (looks along its -z axis, +y is image-up)"""
    K: np.ndarray            # (3, 3)
    pos: np.ndarray          # (3,) world
    xmat: np.ndarray         # (3, 3) camera axes in the world (columns)
    name: str = ""

    def tuple(self):
        return self.K, self.pos, self.xmat


@dataclass
class Obs:
    """what one control step gives the model"""
    images: List[np.ndarray]          # RGB uint8 (H, W, 3), one per camera
    cams: List[Camera]
    q: np.ndarray                     # this arm's joints
    tcp9: np.ndarray                  # TCP position (3) + rot6d (6) in the base frame (from this arm's FK)
    finger: float                     # Franka-equivalent finger opening [m]
    extra: dict = field(default_factory=dict)   # simulator truth for diagnostics ONLY (never a model input)


@dataclass
class Detections:
    """image encoder output for one step: per camera, per object slot"""
    uv: np.ndarray            # (V, N, 2) pixels
    conf: np.ndarray          # (V, N) confidence in [0, 1] (0 = not usable)
    yaw: Optional[np.ndarray] = None   # (V, N, 2) (cos 4psi, sin 4psi) or None


@dataclass
class ObjectSet:
    """the objects as the decision core sees them"""
    xyz: np.ndarray           # (N, 3) base frame; held at the last estimate while unseen
    vis: np.ndarray           # (N,) number of views used / number of cameras (0 = not seen this step)
    extra: np.ndarray         # (N, E) per-object features, e.g. yaw (cos 4psi, sin 4psi, ok); E may be 0
    names: Optional[List[str]] = None   # slot names (None for class-agnostic objects)
    mode: Optional[List[str]] = None    # per object: triangulated / prior / held / none (diagnostics)


@dataclass
class Plan:
    """one decision-core call, already ensembled for THIS step"""
    tcp9: np.ndarray                  # (9,) target TCP (position + rot6d)
    p_close: float                    # gripper close probability
    kv: Optional[np.ndarray] = None   # (6,) posture key vectors v_SE, v_SW (FR3 language, metres)
    sigma: Optional[np.ndarray] = None  # (2,) per key vector, metres
