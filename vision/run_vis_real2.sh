#!/bin/bash
set -e                                   # stop at the first error
cd ~/cross_embody/vision
LOG=~/cross_embody/logs/vis_real2; mkdir -p $LOG
COMMON="--pick_gen /home/ren/cross_embody/fr3_pick_gen/scripts --workers 16 --cube object --table_geom table_top \
  --width 960 --height 540 --cam_pos_std 0.03 --cam_rot_std 3.0 --fovy_std 1.0 --cam_names camA,camB \
  --cube_xy 0.26 0.52 -0.2 0.2 --tape_xy 0.26 0.52 -0.2 0.2 --cube_yaw_deg 45 --p_shadow 0 --jpeg_q 60 95 --img_aug"
UR="--scene_module build_scene_arm --robot_root arm_mount \
  --arm_joint_regex arm_(.*_)?(shoulder_pan|shoulder_lift|elbow|wrist_1|wrist_2|wrist_3)_joint \
  --finger_joint_regex arm_.*finger_joint --ee_site arm_tcp_site --q_home 0 -1.5708 1.5708 -1.5708 -1.5708 0"

echo "[$(date)] 1/5 FR3 train images";  REAL_SCENE=1 python gen_vision_data.py $COMMON --ee_site tcp_site --out ../data/vis_real2/fr3     --n 40000 --seed 12 > $LOG/1_fr3.log 2>&1
echo "[$(date)] 2/5 FR3 val images";    REAL_SCENE=1 python gen_vision_data.py $COMMON --ee_site tcp_site --out ../data/vis_real2/fr3_val --n 2000  --seed 13 > $LOG/2_fr3_val.log 2>&1
echo "[$(date)] 3/5 UR5e test images";  REAL_SCENE=1 NEW_ARM=ur5e_2f140 python gen_vision_data.py $COMMON $UR --out ../data/vis_real2/ur5e_2f140_TEST_ONLY --n 2000 --seed 11 > $LOG/3_ur5e_test.log 2>&1
echo "[$(date)] 4/5 train encoder";     python train_vision_encoder.py --backbone fusion --init runs/vis2_fusion_ep/best.pt \
  --train ../data/vis_real2/fr3 --val ../data/vis_real2/fr3_val --in_hw 544 960 --batch 16 --max_epochs 15 --patience 5 \
  --out runs/vis_real2_fr3 > $LOG/4_train.log 2>&1
echo "[$(date)] 5/5 zero-shot UR5e eval"; python train_vision_encoder.py --eval_only --ckpt runs/vis_real2_fr3/best.pt --backbone fusion \
  --in_hw 544 960 --train ../data/vis_real2/fr3_val --val ../data/vis_real2/ur5e_2f140_TEST_ONLY > $LOG/5_eval_ur5e.log 2>&1
echo "[$(date)] ALL DONE"
cd ~/cross_embody && source env_x3.sh
CKT=$(ls checkpoints/decision_core_vision_xyz*_s42_x3t4.pt | head -1)
ENC=vision/runs/vis_real2_fr3/best.pt; mkdir -p logs/real_scene2
echo "[$(date)] 6/7 closed loop FR3 ($CKT)"
REAL_SCENE=1 $E --ckpt $CKT --seed 3 --ep_seed --encoder $ENC --cube_gate_mm 15 --carry_lock \
  > logs/real_scene2/fr3_s3.log 2>&1
echo "[$(date)] 7/7 closed loop UR5e + 2F-140"
REAL_SCENE=1 $E --ckpt $CKT --robot ur5e_2f140 --control generic --gc_scene table --seed 3 --ep_seed --start_relax \
  --encoder $ENC --cube_gate_mm 15 --carry_lock > logs/real_scene2/ur5e_2f140_s3.log 2>&1
echo "[$(date)] CLOSED LOOP DONE"
