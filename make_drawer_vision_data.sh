#!/bin/bash
# Vision data for the DRAWER task (old environment, the two simulated cameras A / B), FR3 only.
#   cd ~/cross_embody && bash make_drawer_vision_data.sh              (N / N_VAL / WORKERS can be overridden)
#   PREVIEW=1 bash make_drawer_vision_data.sh                          -> 8 images per camera + grid, check first
set -e; set -f
cd ~/cross_embody/vision
export MUJOCO_GL=egl TASK=drawer
N=${N:-15000}; N_VAL=${N_VAL:-1500}; WORKERS=${WORKERS:-16}
PG="--pick_gen $HOME/cross_embody/fr3_pick_gen/scripts --scene_module build_scene"
OBJ="--ee_site tcp_site --cube object --table_geom table_top --handle drawer_handle --cube_yaw_deg 45"
XY="--cube_xy 0.30 0.65 -0.36 0.36 --tape_xy 0.30 0.65 -0.36 0.36"       # off the cabinet: rejected in the script
MODE="--mode_probs random:0.2,home:0.15,hover_cube:0.35,hover_tape:0.1,hover_handle:0.2"
CAMA="--cam_name= --cam_pos 0.85 0.65 0.50 --cam_lookat 0.475 0.025 0.0 --fovy 42 --width 960 --height 540"
CAMB="--cam_name= --cam_pos 0.85 -0.65 0.50 --cam_lookat 0.475 0.025 0.0 --fovy 42 --width 960 --height 540"
if [ "${PREVIEW:-0}" = 1 ]; then N=8; N_VAL=0; WORKERS=1; P=data/visdr_preview; else P=data/visdr; fi
python gen_vision_data.py $PG $OBJ $XY $MODE $CAMA --n $N --workers $WORKERS --seed 41 --out ${P}_camA_train
python gen_vision_data.py $PG $OBJ $XY $MODE $CAMB --n $N --workers $WORKERS --seed 42 --out ${P}_camB_train
if [ "$N_VAL" -gt 0 ]; then
python gen_vision_data.py $PG $OBJ $XY $MODE $CAMA --n $N_VAL --workers $WORKERS --seed 43 --out ${P}_camA_val
python gen_vision_data.py $PG $OBJ $XY $MODE $CAMB --n $N_VAL --workers $WORKERS --seed 44 --out ${P}_camB_val
fi
if [ "${PREVIEW:-0}" = 1 ]; then
python - <<'PY'
from PIL import Image; import numpy as np, glob
ims = [np.array(Image.open(f).resize((480, 270))) for c in "AB" for f in sorted(glob.glob(f"data/visdr_preview_cam{c}_train/rgb/*.png"))[:8]]
Image.fromarray(np.concatenate([np.concatenate(ims[i:i + 4], 1) for i in range(0, len(ims), 4)], 0)).save("data/visdr_preview_grid.png")
print("-> vision/data/visdr_preview_grid.png")
PY
fi