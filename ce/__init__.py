"""cross_embody packaged model: Perception -> Policy -> Controller (see docs/package_design.md)."""
import os as _os
import sys as _sys

ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (ROOT, _os.path.join(ROOT, "vision")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
