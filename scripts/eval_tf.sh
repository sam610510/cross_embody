#!/usr/bin/env bash
# Evaluate the task-free cores (tokens_tf, posture head) on FR3 / UR5e / KUKA:
#   perception taskfree, control layer = generic with the base plane only, anchor blend off.
# Posture settings per arm:
#   none   TCP only, start branch from the FR3 start posture   (= 2026-11-29 main setting)
#   head   the core's posture hint every step, weight 1/sigma^2
# usage:  SEEDS="1" bash scripts/eval_tf.sh            (quick check)
#         SEEDS="1 3 4" bash scripts/eval_tf.sh        (paper; seed 2 stays reserved for the final table)
#         TASKS="drawer" ARMS="ur5e_menagerie" POSTURES="head" SEEDS="1" bash scripts/eval_tf.sh
#         POSTURE_CMP=full OUT=logs/eval_tf10_full SEEDS="1" bash scripts/eval_tf.sh
#   rule-based cores, same control layer (perception is the only difference):
#         PERCEPTION=legacy POSTURES=none OUT=logs/eval_tf10_legacy \
#         PP_CORE=checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_x3t4.pt \
#         DRW_CORE=checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_drw6ns.pt SEEDS="1 3 4" bash scripts/eval_tf.sh
set -u
cd ~/cross_embody
SEEDS=${SEEDS:-1}
TASKS=${TASKS:-"pp drawer"}
ARMS=${ARMS:-"fr3 ur5e_menagerie kuka_iiwa14"}
POSTURES=${POSTURES:-"none head"}
EPS=${EPS:-50}
PP_CORE=${PP_CORE:-checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_pptf.pt}
DRW_CORE=${DRW_CORE:-checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_drwtf.pt}
OUT=${OUT:-logs/eval_tf10}
R_LINK=${R_LINK:-spheres}         # protocol section 10: spheres (0.06 | auto = ablations)
POSTURE_CMP=${POSTURE_CMP:-project} # protocol section 10: project (full, swivel = ablations)
PERCEPTION=${PERCEPTION:-taskfree} # taskfree | legacy (old rule-based cores, comparison only)
PERC_FILT=${PERC_FILT:-none}
PERC_ATTACH=${PERC_ATTACH:-0}      # 1: grasped objects move with the TCP in the filter (cores trained on tokens_tfkf2a)       # none | kf (per-object Kalman filter; cores trained on tokens_tfkf)
mkdir -p "$OUT"
P="--pick_gen $HOME/cross_embody/fr3_pick_gen/scripts --scene_module build_scene --cam_name d435"
A="--ee_site tcp_site --cube object --table_geom table_top --width 768 --height 432"
COMMON="--perception $PERCEPTION --gc_scene base_plane --control generic --anchor_mode off --r_link $R_LINK --posture_cmp $POSTURE_CMP --perc_filt $PERC_FILT $([ "$PERC_ATTACH" = 1 ] && echo --perc_attach)"

for seed in $SEEDS; do for task in $TASKS; do for arm in $ARMS; do for post in $POSTURES; do
  log="$OUT/${task}_${arm}_${post}_s${seed}.log"
  [ -s "$log" ] && grep -q "success" "$log" && { echo "skip $log"; continue; }
  echo "== $task $arm posture=$post seed=$seed -> $log"
  if [ "$task" = pp ]; then
    MUJOCO_GL=egl python decision_core/eval_pp_vision.py --ckpt "$PP_CORE" --robot "$arm" $COMMON \
      --posture "$post" --episodes "$EPS" --seed "$seed" --test_scene $P $A > "$log" 2>&1
  else
    sp=$([ "$post" = none ] && echo fr3 || echo head)
    TASK=drawer MUJOCO_GL=egl python decision_core/eval_drawer.py --ckpt "$DRW_CORE" --robot "$arm" $COMMON \
      --posture "$post" --start_src "$sp" --episodes "$EPS" --seed "$seed" > "$log" 2>&1
  fi
  tail -n 4 "$log"
done; done; done; done
