#!/bin/bash
# Vision data in the REAL lab scene (diamond table, webcams camA / camB, UR5e + 2F-140 in the images).
#   cd ~/cross_embody && bash make_real_vision_data.sh            (N_UR / N_FR3 / WORKERS can be overridden)
#   PREVIEW=1 bash make_real_vision_data.sh                       -> 8 images per arm + grid, to check first
set -e; set -f          # no globbing: the joint regexes contain * and ?
cd ~/cross_embody
export MUJOCO_GL=egl REAL_SCENE=1
N_UR=${N_UR:-2000}; N_FR3=${N_FR3:-40000}; WORKERS=${WORKERS:-16}
PG="--pick_gen $HOME/cross_embody/fr3_pick_gen/scripts"
# objects a bit beyond the usable region (x 0.30-0.48, y +-0.16), always >= 4 cm inside the diamond table
XY="--cube_xy 0.26 0.52 -0.20 0.20 --tape_xy 0.26 0.52 -0.20 0.20 --table_margin 0.04"
CAM="--cam_names camA,camB --width 960 --height 540 --cam_pos_std 0.03 --cam_rot_std 3 --fovy_std 1"
DR="--env_dr mild --p_shadow 0 --jpeg_q 60 95 --img_aug --cube_yaw_deg 45"
UR="--scene_module build_scene_arm --robot_root arm_mount --ee_site arm_tcp_site \
    --arm_joint_regex arm_(.*_)?(shoulder_pan|shoulder_lift|elbow|wrist_1|wrist_2|wrist_3)_joint \
    --finger_joint_regex arm_.*finger_joint --q_home 0 -1.5708 1.5708 -1.5708 -1.5708 0 --cube object --table_geom table_top"
FR="--scene_module build_scene --ee_site tcp_site --cube object --table_geom table_top"
if [ "${PREVIEW:-0}" = 1 ]; then N_UR=8; N_FR3=8; WORKERS=1; OUT=data/vis_real_preview; else OUT=data/vis_real; fi
cd vision
NEW_ARM=ur5e_2f140 python gen_vision_data.py $PG $UR $XY $CAM $DR --n $N_UR --workers $WORKERS --seed 11 --out ../$OUT/ur5e_2f140_TEST_ONLY
python gen_vision_data.py $PG $FR $XY $CAM $DR --n $N_FR3 --workers $WORKERS --seed 12 --out ../$OUT/fr3
if [ "${PREVIEW:-0}" = 1 ]; then
python - <<'PY'
from PIL import Image; import numpy as np, glob
ims = [np.array(Image.open(f).resize((480, 270))) for d in ("ur5e_2f140", "fr3")
       for f in sorted(glob.glob(f"../data/vis_real_preview/{d}/rgb/*.png"))[:8]]
Image.fromarray(np.concatenate([np.concatenate(ims[i:i + 4], 1) for i in range(0, len(ims), 4)], 0)).save(
    "../data/vis_real_preview/grid.png"); print("-> data/vis_real_preview/grid.png")
PY
fi