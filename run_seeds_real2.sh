#!/bin/bash
cd ~/cross_embody && source env_x3.sh
CKT=$(ls checkpoints/decision_core_vision_xyz*_s42_x3t4.pt | head -1)
ENC=vision/runs/vis_real2_fr3/best.pt; O=logs/real_scene2; mkdir -p $O
G="--ep_seed --encoder $ENC --cube_gate_mm 15 --carry_lock"
for S in 1 4; do
  echo "[$(date)] seed $S FR3";  REAL_SCENE=1 $E --ckpt $CKT --seed $S $G > $O/fr3_s$S.log 2>&1
  echo "[$(date)] seed $S UR5e"; REAL_SCENE=1 $E --ckpt $CKT --robot ur5e_2f140 --control generic --gc_scene table \
                                   --start_relax --seed $S $G > $O/ur5e_2f140_s$S.log 2>&1
done
echo "[$(date)] DONE"
