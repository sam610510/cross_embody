"""
Slot-swap test: does the decision core RECOGNISE the objects, or does it only read which slot a token is in?

The object-set core adds a learned identity embedding per slot (obj_id[i] = "slot i is the cube"). Here the token
CONTENTS of two slots are exchanged (positions / visibility / extras move, the identity embeddings stay), on the
validation episodes, offline (no simulation):

  normal   cube token in the cube slot
  swapped  the cube's token in the tape slot and the tape's token in the cube slot

For every sample whose next gripper event concerns object i (anc target), the predicted motion over the chunk is
compared with the direction to
  true      where object i really is
  slot      where the token now in slot i says (= the other object's position after the swap)
cos > 0.5 to "slot" after the swap -> the core follows the slot label (it does not recognise the object);
cos staying with "true"            -> it uses something else (e.g. where objects usually are in this task).

usage: python tests/slot_swap.py --ckpt checkpoints/<core>.pt --dataset expert_pp_se [--swap cube,tape]
"""
import argparse
import os
import sys

import numpy as np
import torch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "fr3_pick_gen", "scripts"))
import decision_core_dataset as _dcd  # noqa: E402
from decision_core.model import load_frozen_stage1  # noqa: E402
from decision_core.vision_core import load_vision_core, tcp_tokens  # noqa: E402
from decision_core.vision_dataset import build_vision_datasets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tok_dir", default=None, help="default: the one the core was trained with (else tokens2)")
    ap.add_argument("--swap", default=None, help="two object names, default: the first two of the core")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max_batches", type=int, default=40)
    ap.add_argument("--min_move_mm", type=float, default=5.0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(R, a.ckpt)
    core, cfg = load_vision_core(ck, dev)
    if cfg.get("space") != "tcp" or cfg.get("coord") != "xyz":
        raise SystemExit("needs a task-space xyz core")
    objs = list(cfg.get("objs") or [])
    legacy = not objs                     # old cube-history + tape-goal core: slots are cube (history) / tape (goal)
    if legacy:
        objs = ["cube", "tape"]
    i0, i1 = ([objs.index(n) for n in a.swap.split(",")] if a.swap else [0, 1])
    use_tcp = bool(cfg.get("use_tcp", False))
    K, T = int(cfg["chunk"]), int(cfg["t_history"])
    _dcd.CHUNK = K
    tok_dir = a.tok_dir or cfg.get("tok_dir") or "tokens2"
    xkw = {} if legacy else dict(objs=objs, n_extra=int(cfg.get("n_extra", 0)))
    _, va = build_vision_datasets(a.dataset, T, coord="xyz", tok_dir=tok_dir, n_freq=int(cfg["n_freq"]), use_z=False,
                                  **xkw)
    fk, _, _, _ = load_frozen_stage1(device=dev)
    dl = torch.utils.data.DataLoader(va, batch_size=a.batch, shuffle=True, num_workers=2, drop_last=False,
                                     generator=torch.Generator().manual_seed(0))
    res = {"normal": [], "swapped": []}
    err = {"normal": [], "swapped": []}
    for bi, b in enumerate(dl):
        if bi >= a.max_batches:
            break
        with torch.no_grad():
            qh = b["q_hist"].to(dev)
            z = fk.forward(qh.reshape(-1, 7))[:, :9].view(qh.shape[0], qh.shape[1], 9)
            f = b["finger_hist"].to(dev)
            tok = b["cube_hist"].to(dev)                  # object set: (B, T, N, tok); legacy: cube (B, T, tok)
            goal = b["tape_goal"].to(dev) if legacy else None                     # legacy: tape token (B, tok)
            tcp = tcp_tokens(fk, qh, None, None, None, int(cfg["n_freq"]), coord="xyz") if use_tcp else None
            qc = b["q_chunk"].to(dev)
            tcp_true = fk.forward(qc.reshape(-1, 7))[:, :3].view(qc.shape[0], K, 3)
            now = z[:, -1, :3]
            if legacy:                                    # gripper open -> working on the cube, closed -> the tape
                sel = (b["closed_now"].to(dev) > 0.5).long()
                otrue = torch.stack([b["obj_now"].to(dev), b["place_now"].to(dev)], 1)
            else:
                sel = b["anc_sel"][:, 0].to(dev)                                  # object of the next gripper event
                otrue = b["obj_true"].to(dev)                                     # (B, N, 3)
            for name in ("normal", "swapped"):
                kw = dict(noise=torch.zeros(tok.shape[0], K, 9, device=dev)) if core.head == "flow" else {}
                if legacy:
                    c_in, g_in = tok, goal
                    if name == "swapped":                 # tape token as the cube history, current cube as the goal
                        c_in, g_in = goal[:, None].expand_as(tok).clone(), tok[:, -1].clone()
                    out, _ = core(z, f, c_in, g_in, tcp, **kw)
                else:
                    t_in = tok.clone()
                    if name == "swapped":
                        t_in[:, :, [i0, i1]] = tok[:, :, [i1, i0]]
                    out, _ = core(z, f, t_in, None, tcp, **kw)
                pred = out[..., :3]                                               # (B, K, 3)
                err[name].append((pred - tcp_true).norm(dim=-1).mean(-1).cpu())
                mv = pred[:, -1] - now
                ok = (sel <= max(i0, i1)) & ((sel == i0) | (sel == i1)) & (mv.norm(dim=-1) > a.min_move_mm / 1000)
                if not ok.any():
                    continue
                idx = torch.nonzero(ok)[:, 0]
                s = sel[idx]
                tgt_true = otrue[idx, s]                                          # where the object really is
                other = torch.where(s == i0, torch.full_like(s, i1), torch.full_like(s, i0))
                tgt_slot = otrue[idx, other] if name == "swapped" else tgt_true  # what slot s now says
                cos = lambda v, w: (torch.nn.functional.cosine_similarity(v[:, :2], w[:, :2], dim=-1))
                res[name].append(torch.stack([cos(mv[idx], tgt_true - now[idx]), cos(mv[idx], tgt_slot - now[idx]),
                                              s.float()], 1).cpu())
    print(f"core {os.path.basename(ck)}  objects {objs}  swap {objs[i0]} <-> {objs[i1]}  tokens {tok_dir}")
    for name in ("normal", "swapped"):
        e = torch.cat(err[name]) * 1000
        r = torch.cat(res[name]) if res[name] else torch.zeros(0, 3)
        line = f"  {name:8s} chunk TCP error to the expert: median {e.median():.1f} mm"
        for k in (i0, i1):
            rk = r[r[:, 2] == k]
            if len(rk):
                line += (f" | working on {objs[k]} (n={len(rk)}): motion toward its TRUE position cos {rk[:, 0].mean():+.2f}"
                         + (f", toward its SLOT position cos {rk[:, 1].mean():+.2f}" if name == "swapped" else ""))
        print(line)
    print("  reading: swapped 'SLOT' cos high and 'TRUE' cos low -> the core follows the slot label, not the object")


if __name__ == "__main__":
    main()
