#!/bin/bash
# encoder with a wider cube hue range (yellow-green .. cyan) for the real teal-green cube; FR3 renders only
set -e
cd ~/cross_embody/vision; LOG=~/cross_embody/logs/vis_real4; mkdir -p $LOG
HUE="--cube_hue_range -25 90"
COMMON="--pick_gen /home/ren/cross_embody/fr3_pick_gen/scripts --workers 16 --cube object --table_geom table_top \
  --width 960 --height 540 --cam_pos_std 0.03 --cam_rot_std 3.0 --fovy_std 1.0 --cam_names camA,camB \
  --cube_xy 0.26 0.52 -0.2 0.2 --tape_xy 0.26 0.52 -0.2 0.2 --cube_yaw_deg 45 --p_shadow 0 --jpeg_q 60 95 --img_aug $HUE"
UR="--scene_module build_scene_arm --robot_root arm_mount \
  --arm_joint_regex arm_(.*_)?(shoulder_pan|shoulder_lift|elbow|wrist_1|wrist_2|wrist_3)_joint \
  --finger_joint_regex arm_.*finger_joint --ee_site arm_tcp_site --q_home 0 -1.5708 1.5708 -1.5708 -1.5708 0"
echo "[$(date)] 1/5 FR3 train images, wide cube hue (40k)"
REAL_SCENE=1 python gen_vision_data.py $COMMON --ee_site tcp_site --out ../data/vis_real4/fr3 --n 40000 --seed 22 > $LOG/1_fr3.log 2>&1
echo "[$(date)] 2/5 FR3 val (2k)"
REAL_SCENE=1 python gen_vision_data.py $COMMON --ee_site tcp_site --out ../data/vis_real4/fr3_val --n 2000 --seed 23 > $LOG/2_val.log 2>&1
echo "[$(date)] 3/5 UR5e + 2F-140 test (2k)"
REAL_SCENE=1 NEW_ARM=ur5e_2f140 python gen_vision_data.py $COMMON $UR --out ../data/vis_real4/ur5e_2f140_TEST_ONLY --n 2000 --seed 21 > $LOG/3_ur.log 2>&1
echo "[$(date)] 4/5 fine-tune from vis_real2_fr3"
python train_vision_encoder.py --backbone fusion --init runs/vis_real2_fr3/best.pt \
  --train ../data/vis_real4/fr3 --val ../data/vis_real4/fr3_val --in_hw 544 960 --batch 16 --max_epochs 10 --patience 4 \
  --out runs/vis_real4_fr3 > $LOG/4_train.log 2>&1
echo "[$(date)] 5/5 checks: UR5e images + closed-loop UR5e grasp (sim, seed 3)"
python train_vision_encoder.py --eval_only --ckpt runs/vis_real4_fr3/best.pt --backbone fusion --in_hw 544 960 \
  --train ../data/vis_real4/fr3_val --val ../data/vis_real4/ur5e_2f140_TEST_ONLY > $LOG/5_eval_ur.log 2>&1
cd ~/cross_embody && source env_x3.sh
REAL_SCENE=1 $E --ckpt checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_x3t4.pt --robot ur5e_2f140 --control generic \
  --gc_scene table --seed 3 --ep_seed --start_relax --encoder vision/runs/vis_real4_fr3/best.pt --cube_gate_mm 15 --carry_lock \
  > $LOG/6_closed_ur5e_s3.log 2>&1
echo "[$(date)] DONE"