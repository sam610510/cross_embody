"""
Policy: wraps the decision core (decision_core.vision_core, object-set task-space core) with its input history and
the chunk ensembling. Input: object set + this arm's TCP and finger. Output: Plan for THIS step.

Posture is OUTPUT only (posture head: key vectors + sigma, FR3 language). The arm's own posture never enters.
"""
import numpy as np
import torch

from ce.datatypes import ObjectSet, Plan
from decision_core.model_chunk import ChunkRunner
from decision_core.vision_core import REL_M, XYZ_C, load_vision_core, xyz_tokens


class Policy:
    def __init__(self, ckpt, device="cpu", chunk_exec=1, ensemble=True, ens_m=0.1, flow_steps=None, seed=0):
        self.dev = torch.device(device)
        self.core, self.cfg = load_vision_core(ckpt, self.dev)
        c = self.cfg
        if c.get("space") != "tcp" or not c.get("objs"):
            raise ValueError("Policy needs an object-set task-space core (--space tcp --objs ...)")
        self.objs = list(c["objs"])
        self.N, self.NE = len(self.objs), int(c.get("n_extra", 0))
        self.T, self.K, self.nf = int(c["t_history"]), int(c["chunk"]), int(c["n_freq"])
        self.use_tcp = bool(c.get("use_tcp", False))
        self.has_post = bool(self.core.posture_head)
        self.runner = ChunkRunner(self.K, chunk_exec, ensemble, ens_m)
        self.flow_steps = flow_steps
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.t = 0

    # ------------------------------------------------------------------ tokens
    def tokens(self, objs: ObjectSet):
        """ObjectSet (slots in the core's order) -> (N, tok) tensor"""
        if objs.names is not None and list(objs.names) != self.objs:
            idx = [list(objs.names).index(o) for o in self.objs]
            xyz, vis, ex = objs.xyz[idx], objs.vis[idx], objs.extra[idx]
        else:
            xyz, vis, ex = objs.xyz, objs.vis, objs.extra
        xyz = np.where(np.isfinite(xyz), xyz, np.asarray(XYZ_C)[None])        # never seen yet: workspace centre
        tok = xyz_tokens(torch.tensor(xyz, dtype=torch.float32, device=self.dev),
                         torch.tensor(vis, dtype=torch.float32, device=self.dev), self.nf)
        if self.NE:
            e = torch.zeros(self.N, self.NE, device=self.dev)
            if ex.shape[1]:
                n = min(self.NE, ex.shape[1])
                e[:, :n] = torch.tensor(ex[:, :n], dtype=torch.float32, device=self.dev)
            tok = torch.cat([tok, e], -1)
        return tok

    # ------------------------------------------------------------------ episode
    def reset(self, tcp9, finger, objs: ObjectSet, start_noise=0.001):
        """history filled with the first observation (small position noise on the older TCP frames, as before)"""
        z0 = torch.as_tensor(tcp9, dtype=torch.float32, device=self.dev)
        pn = lambda: torch.cat([torch.randn(3, device=self.dev, generator=self.gen) * start_noise,
                                torch.zeros(6, device=self.dev)])
        self.zh = [z0 + pn() for _ in range(self.T - 1)] + [z0.clone()]
        self.fh = [float(finger)] * self.T
        tok = self.tokens(objs)
        self.oh = [tok.clone() for _ in range(self.T)]
        if self.use_tcp:
            raise NotImplementedError("use_tcp cores are not packaged yet")
        self.runner.reset(); self.t = 0

    def push(self, tcp9, finger, objs: ObjectSet):
        self.zh = self.zh[1:] + [torch.as_tensor(tcp9, dtype=torch.float32, device=self.dev)]
        self.fh = self.fh[1:] + [float(finger)]
        self.oh = self.oh[1:] + [self.tokens(objs)]

    def raw(self):
        """one core call -> chunk (K, 9 [+8]), p_close (K,)"""
        hist = torch.stack(self.zh)[None]
        f_hist = torch.tensor([self.fh], dtype=torch.float32, device=self.dev)
        obj_hist = torch.stack(self.oh)[None]
        with torch.no_grad():
            o, l = self.core(hist, f_hist, obj_hist, None, None, steps=self.flow_steps) \
                if self.core.head == "flow" else self.core(hist, f_hist, obj_hist, None, None)
        o = o[0]
        if self.has_post:
            kv, lv = self.core.last_post
            o = torch.cat([o, kv[0], torch.exp(0.5 * lv[0].clamp(-8, 8)) * REL_M], -1)
        return o, torch.sigmoid(l[0])

    def __call__(self) -> Plan:
        out, p = self.runner(self.t, self.raw)
        self.t += 1
        out = out.detach().cpu().numpy().reshape(-1)
        kv = sg = None
        if self.has_post:
            kv, sg = out[-8:-2], out[-2:]
        return Plan(tcp9=out[:9], p_close=float(p), kv=kv, sigma=sg)
