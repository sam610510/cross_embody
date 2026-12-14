#!/usr/bin/env bash
# Add a new arm to the FR3-trained system -- fixed procedure, nothing tuned in between.
# Everything the new arm gets is written into ONE folder of its own:
#
#   checkpoints/arms/<ARM><TAG>/
#     encoder.pt        Stage 2  : arm joints -> FR3 latent   (posture-aware contrastive alignment)
#     decoder.pt        Stage 2b : intent -> this arm's joints + tilt (distilled from the arm's own teacher)
#     manifest.json     arm, recipe, git commit, date, check results
#     fk_check.log  calib_ee_rotation.log  stage2.log  decoder.log  eval_*.log
#
#   1. FK check      FK encoder (robots.yaml) == physics model in the scene (TCP, 20 random poses, < 2 mm)
#   1b orientation   ee_rotation matches the FR3 convention (< 2 deg)
#   2. Stage 2       encoder.pt   (train_stage2_posture.py, fixed recipe)
#   2b Stage 2b      decoder.pt   (train_arm_decoder.py: teacher = optimisation on THIS arm's own model, student = MLP)
#   3. zero-shot     FR3 vision decision core + image encoder unchanged, eval with --arm_dir:
#                    test seed 1, 50 episodes: random targets / holdout cube / holdout place
#
# Nothing here reads FR3 or new-arm demonstrations; the decision core and the image encoder are not touched.
#
#   cd ~/cross_embody; source env_x3.sh
#   ARM=kuka_iiwa14 TAG=_v3 bash scripts/add_arm.sh 2>&1 | tee logs/add_arm_kuka_iiwa14_v3.log
set -eo pipefail
cd ~/cross_embody
export MUJOCO_GL=egl
ARM=${ARM:-ur5e_menagerie}             # robots.yaml entry
TAG=${TAG:-_v3}
SEED=${SEED:-0}
CK=${CK:-checkpoints/decision_core_vision_xyz_K10_bi_l10_h8_s42_x3s4.pt}   # FR3 vision core (frozen)
EVAL_EPS=${EVAL_EPS:-50}
EXTRA=${EXTRA:-}                       # extra eval flags, fixed for the whole run
S2_FLAGS=${S2_FLAGS:---elbow_up --s_psi_deg 15 --posture_term keypoints}   # fixed Stage 2 recipe
DEC_FLAGS=${DEC_FLAGS:---tilt_max 30}                                      # fixed Stage 2b recipe
DEC_KIND=${DEC_KIND:-posture}          # posture: v3 decoder decides the posture from the current joints (default)
                                       # tilt:    v2 decoder (tilt / start pose only, IK from the current joints)
if [ "$DEC_KIND" = posture ]; then DEC_SCRIPT=scripts/train_arm_posture_decoder.py; else DEC_SCRIPT=scripts/train_arm_decoder.py; fi
SKIP_EVAL=${SKIP_EVAL:-0}
AD=checkpoints/arms/${ARM}${TAG}
P="--pick_gen $HOME/cross_embody/fr3_pick_gen/scripts --scene_module build_scene --cam_name d435"
A="--ee_site tcp_site --cube object --table_geom table_top --width 768 --height 432"

if [ -e "$AD" ]; then echo "!! $AD exists -- refusing to overwrite (move it or use another TAG)"; exit 1; fi
# every arm needs its own home pose (elbow up, gripper down) in robots.yaml: the IK of Stage 2, the teacher and the
# control layer all start from it; without it they start at all-zero joints and land on elbow-down solutions
python -c "import yaml,sys; c=yaml.safe_load(open('configs/robots.yaml'))['$ARM']; sys.exit(0 if c.get('ik_seed') else 1)" \
  || { echo "!! robots.yaml entry $ARM has no ik_seed (the arm's home pose: elbow up, gripper pointing down) -- add it first"; exit 1; }
mkdir -p "$AD"
echo "==== add_arm  ARM=$ARM TAG=$TAG SEED=$SEED -> $AD   core=$CK  stage2: $S2_FLAGS  stage2b: $DEC_FLAGS  eval extra: '$EXTRA'  $(date)"

echo "==== 1/4 FK check"
NEW_ARM=$ARM python - <<EOF 2>&1 | tee "$AD/fk_check.log"
import os, sys, numpy as np, torch, mujoco
R = os.path.expanduser("~/cross_embody")
for p in (R, os.path.join(R, "scripts"), os.path.join(R, "fr3_pick_gen", "scripts")):
    sys.path.insert(0, p)
import train_stage2_align as T
from fk_encoder.fk_encoder import FKEncoder
import build_scene_arm as B
cfg = B.robot_cfg(); dof = int(cfg["arm_dof"]); gp = B.PREFIX + B.gripper_prefix(cfg)
m = B.build_model(); d = mujoco.MjData(m)
enc = FKEncoder("$ARM", T.ROBOTS_YAML, project_root=R, device="cpu"); T.setup_target("$ARM", enc)
mount = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, B.MOUNT)
def under(b):
    while b > 0:
        if b == mount: return True
        b = m.body_parentid[b]
    return False
hinge = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
arm_j = [j for j in range(m.njnt) if under(m.jnt_bodyid[j]) and int(m.jnt_type[j]) in hinge
         and not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(gp)][:dof]
print("arm joints:", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in arm_j])
qadr = [m.jnt_qposadr[j] for j in arm_j]
lim = np.asarray(T.TGT_JOINT_LIMITS, float).reshape(dof, 2).clip(-np.pi, np.pi)
site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, B.TCP_SITE)
rng = np.random.default_rng(0); err = []
for _ in range(20):
    q = rng.uniform(lim[:, 0], lim[:, 1]); d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
    p = enc.forward(torch.tensor(q[None], dtype=torch.float32))[0, :3].numpy()
    err.append(np.linalg.norm(p - d.site_xpos[site]) * 1000)
print(f"TCP |FK encoder - physics| over 20 random poses: max {max(err):.2f} mm, median {np.median(err):.2f} mm")
if max(err) > 2.0:
    raise SystemExit("FK check FAILED (> 2 mm): fix configs/robots.yaml before aligning")
EOF
FK_MAX=$(grep -oE "max [0-9.]+ mm" "$AD/fk_check.log" | awk '{print $2}')

echo "==== 1b orientation check (ee_rotation vs the FR3 convention)"
python scripts/calib_ee_rotation.py --arm "$ARM" 2>&1 | tee "$AD/calib_ee_rotation.log" | grep -E "fr3\]|required|ee_rotation:"
OFF=$(grep -oE "[0-9.]+ deg from the current entry" "$AD/calib_ee_rotation.log" | awk '{print $1}' | sort -g | head -1)
[ -n "$OFF" ] || { echo "!! orientation check failed to run"; exit 1; }
awk -v o="$OFF" 'BEGIN{exit !(o < 2.0)}' || { echo "!! ee_rotation is ${OFF} deg off the FR3 convention: put the printed ee_rotation into robots.yaml"; exit 1; }

echo "==== 2/4 Stage 2 encoder -> $AD/encoder.pt"
python scripts/train_stage2_posture.py --robot "$ARM" --tag "$TAG" --seed "$SEED" --cache_tag "_s$SEED$TAG" $S2_FLAGS \
    --out "$AD/encoder.pt" 2>&1 | tee "$AD/stage2.log"

echo "==== 3/4 Stage 2b decoder -> $AD/decoder.pt"
python $DEC_SCRIPT --arm "$ARM" --tag "$TAG" --seed "$SEED" $DEC_FLAGS \
    --out "$AD/decoder.pt" 2>&1 | tee "$AD/decoder.log" | grep -vE "^\[student ep"

python - <<EOF
import json, subprocess, datetime
git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True).stdout.strip()
json.dump(dict(arm="$ARM", tag="$TAG", seed=$SEED, created=datetime.datetime.now().isoformat(timespec="seconds"),
               git_commit=git("rev-parse", "--short", "HEAD"), git_dirty=bool(git("status", "--porcelain", "--", "*.py")),
               decision_core="$CK", stage2_flags="$S2_FLAGS", stage2b_flags="$DEC_FLAGS", stage2b_kind="$DEC_KIND",
               fk_check_max_mm=float("${FK_MAX:-nan}"), ee_rotation_off_deg=float("$OFF"),
               files=dict(encoder="encoder.pt", decoder="decoder.pt")),
          open("$AD/manifest.json", "w"), indent=2)
print("manifest -> $AD/manifest.json")
EOF

[ "$SKIP_EVAL" = 1 ] && { echo "==== done (eval skipped) $(date)"; exit 0; }
echo "==== 4/4 zero-shot vision eval ($EVAL_EPS episodes, test seed 1) with --arm_dir $AD"
E="python decision_core/eval_pp_vision.py $P $A --ckpt $CK --test_scene --episodes $EVAL_EPS --robot $ARM --arm_dir $AD $EXTRA"
G="behaviour|grasped episodes|vision:|goal:|==>|start poses had|arm folder|Stage 2b|posture continuity"
$E                                             2>&1 | tee "$AD/eval_normal.log"     | grep -E "$G"
$E --target_split holdout --holdout_which cube  2>&1 | tee "$AD/eval_hold_cube.log"  | grep -E "$G"
$E --target_split holdout --holdout_which place 2>&1 | tee "$AD/eval_hold_place.log" | grep -E "$G"
echo "==== done $(date)"