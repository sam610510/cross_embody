"""
Figures of the perception pipeline for slides (called from decision_core/eval_pp_vision.py --fig_dir).

For the two fixed cameras at one time step it saves, per camera:
  1_rgb.png          the rendered camera image (what the robot sees)
  2_dino_pca.png     frozen DINOv2-S patch features (last two blocks), first 3 principal components as RGB
                     (PCA fitted on both cameras together, so the colours mean the same in A and B)
  3_resnet_pca.png   trainable ResNet18 layer1-2 detail features (stride 8), PCA as RGB
  4_fused_pca.png    fused features (DINO semantic + ResNet detail, after the fuse convs), PCA as RGB
  5_heat_cube.png    cube heatmap (spatial softmax) over the image + predicted keypoint (circle) + true (white dot)
  6_heat_tape.png    same for the tape
and one panel.png with all of them (rows = cameras), plus info.txt (keypoints, confidence, pixel errors,
triangulated 3D position).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def _pca_rgb(feats, out_hw):
    """feats: list of (C, h, w) tensors -> list of (H, W, 3) uint8, one PCA over all of them"""
    X = torch.cat([f.flatten(1).T for f in feats], 0).float()          # (N, C)
    X = X - X.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(X, q=3, center=False)
    out, i = [], 0
    P = X @ V[:, :3]
    lo, hi = P.quantile(0.01, 0), P.quantile(0.99, 0)
    P = ((P - lo) / (hi - lo + 1e-9)).clamp(0, 1)
    for f in feats:
        n = f.shape[1] * f.shape[2]
        im = P[i:i + n].T.reshape(3, f.shape[1], f.shape[2])
        i += n
        im = F.interpolate(im[None], size=out_hw, mode="nearest")[0]
        out.append((im.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    return out


def _dino_sim(rgb, c3, ref, uv_ref):
    """cosine similarity of every DINO patch to the reference feature ref (C,) -> overlay; uv_ref marked"""
    H, W = rgb.shape[:2]
    f = F.normalize(c3.float(), dim=0)
    sim = (f * F.normalize(ref.float(), dim=0)[:, None, None]).sum(0)          # (h14, w14), -1..1
    sim = ((sim - sim.min()) / (sim.max() - sim.min() + 1e-9)).cpu().numpy()
    h = np.asarray(Image.fromarray((sim * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) / 255.0
    cmap = np.stack([h, 0.2 * h, 1 - h], -1) * 255                             # blue = different, red = same
    img = (0.45 * rgb.astype(np.float32) + 0.55 * cmap).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    u, v = uv_ref
    dr.rectangle([u - 10, v - 10, u + 10, v + 10], outline=(255, 255, 255), width=3)
    return np.asarray(im)


def _heat(rgb, prob, col, uv_pred, uv_true):
    H, W = rgb.shape[:2]
    h = prob / (prob.max() + 1e-12)
    h = np.asarray(Image.fromarray((h * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) / 255.0
    a = (0.7 * h)[..., None]
    img = (rgb.astype(np.float32) * (1 - a) + np.array(col, np.float32) * a).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    u, v = uv_pred
    dr.ellipse([u - 9, v - 9, u + 9, v + 9], outline=(255, 255, 0), width=3)
    if uv_true is not None:
        u, v = uv_true
        dr.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 255, 255))
    return np.asarray(im)


@torch.no_grad()
def dump(enc, x, imgs, uv, conf, uv_true, out_dir, xyz=None, xyz_true=None):
    """enc: ObjectEncoder (fusion); x: (2, 3, h, w) encoder input in [0, 1]; imgs: 2 full-size RGB (H, W, 3);
    uv: (2 cams, 2 obj, 2) predicted keypoints in full-image pixels; conf (2, 2); uv_true (2, 2, 2) or None"""
    os.makedirs(out_dir, exist_ok=True)
    H, W = imgs[0].shape[:2]
    e = enc
    if not hasattr(e, "dino_features") and hasattr(e, "enc"):
        e = e.enc
    xin = (x.float() - e.mean) / e.std
    H8, W8 = x.shape[-2] // e.STRIDE, x.shape[-1] // e.STRIDE
    c3 = e.dino_features(xin).float()                                   # (2, 768, h14, w14)
    top = F.interpolate(e.top(c3), size=(H8, W8), mode="bilinear", align_corners=False)
    det = e.lat(e.layer2(e.layer1(e.stem(xin)))) if e.backbone == "fusion" else torch.zeros_like(top)
    f = e.fuse(top + det)
    o = e._heads(f.float(), c3, x.device)
    prob = o["prob"].float().cpu().numpy()                              # (2, K, h8, w8)
    dino = _pca_rgb([c3[i] for i in range(2)], (H, W))
    # DINO similarity: take the DINO feature at the cube's TRUE position in camera A, then show in BOTH cameras how
    # similar every patch is to it -- if DINO "knows" what a cube is, only the cube lights up (also in camera B)
    hh, ww = c3.shape[-2:]
    ua = uv_true[0, 0] if uv_true is not None else uv[0, 0]
    iy = int(np.clip(ua[1] / H * hh, 0, hh - 1)); ix = int(np.clip(ua[0] / W * ww, 0, ww - 1))
    ref = c3[0, :, iy, ix]
    sims = [_dino_sim(imgs[c], c3[c], ref, ua if c == 0 else (uv_true[1, 0] if uv_true is not None else uv[1, 0]))
            for c in range(2)]
    res = _pca_rgb([det[i] for i in range(2)], (H, W))
    fus = _pca_rgb([f[i] for i in range(2)], (H, W))
    rows = []
    names = ["A", "B"]
    for c in range(2):
        d = os.path.join(out_dir, f"cam{names[c]}")
        os.makedirs(d, exist_ok=True)
        hc = _heat(imgs[c], prob[c, 0], (255, 40, 40), uv[c, 0], None if uv_true is None else uv_true[c, 0])
        ht = _heat(imgs[c], prob[c, 1], (40, 255, 40), uv[c, 1], None if uv_true is None else uv_true[c, 1])
        for nm, im in (("1_rgb", imgs[c]), ("2_dino_pca", dino[c]), ("2b_dino_sim_cube", sims[c]),
                       ("3_resnet_pca", res[c]), ("4_fused_pca", fus[c]), ("5_heat_cube", hc), ("6_heat_tape", ht)):
            Image.fromarray(np.ascontiguousarray(im)).save(os.path.join(d, f"{nm}.png"))
        rows.append(np.concatenate([imgs[c], dino[c], sims[c], res[c], fus[c], hc, ht], 1))
    panel = np.concatenate(rows, 0)
    s = 0.5
    Image.fromarray(panel).resize((int(panel.shape[1] * s), int(panel.shape[0] * s)), Image.BILINEAR) \
        .save(os.path.join(out_dir, "panel.png"))
    with open(os.path.join(out_dir, "info.txt"), "w") as fh:
        fh.write("columns: camera image | DINOv2 PCA | DINOv2 similarity to the cube patch (camera A) | ResNet detail PCA "
                 "| fused PCA | cube heatmap | tape heatmap\n")
        for c in range(2):
            for k, obj in enumerate(("cube", "tape")):
                err = "" if uv_true is None else f"  err {np.linalg.norm(uv[c, k] - uv_true[c, k]):.1f} px"
                fh.write(f"cam {names[c]} {obj}: keypoint ({uv[c, k, 0]:.1f}, {uv[c, k, 1]:.1f}) px, "
                         f"confidence {conf[c, k]:.2f}{err}\n")
        if xyz is not None:
            for k, obj in enumerate(("cube", "tape")):
                if xyz[k] is None:
                    continue
                t = "" if xyz_true is None else (f", true ({', '.join(f'{v:.3f}' for v in xyz_true[k])}), "
                                                 f"error {np.linalg.norm(np.asarray(xyz[k]) - xyz_true[k]) * 1000:.1f} mm")
                fh.write(f"triangulated {obj}: ({', '.join(f'{v:.3f}' for v in xyz[k])}) m{t}\n")
    return os.path.join(out_dir, "panel.png")