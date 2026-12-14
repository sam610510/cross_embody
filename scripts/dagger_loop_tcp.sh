#!/usr/bin/env bash
# The SAME protocol that produced the latent core _x3s4 (dagger_loop_v6.sh, TAG=_x3s), for the TASK-SPACE core:
#   round 0 : train EPOCHS0 epochs from scratch on BASE (expert_pp_se)
#   round r : the current core collects EPS episodes on the FR3 (state expert relabels, --trigger state)
#             -> precompute latents -> render + encode + triangulate (two cameras) -> train EPOCHS more epochs
#                (init from the current core, BASE + all of THIS chain's DAgger rounds) -> quick eval
# Differences to the latent chain, on purpose: --space tcp, history length T_HIST, head HEAD; quick evals on the
# DEVELOPMENT seed 3 (--ep_seed), never on the test seed 1. Only the FR3 is used: UR5e / KUKA stay zero-shot.
#
#   cd ~/cross_embody; source env_x3.sh
#   T_HIST=1 HEAD=mse  PREFIX=expert_pp_se_tdag  TAG=_x3t  bash scripts/dagger_loop_tcp.sh 2>&1 | tee logs/dagger_x3t.log
#   T_HIST=1 HEAD=flow PREFIX=expert_pp_se_tfdag TAG=_x3tf bash scripts/dagger_loop_tcp.sh 2>&1 | tee logs/dagger_x3tf.log
# Resume after a crash: the same command (finished rounds / collected datasets are skipped).
set -euo pipefail
cd ~/cross_embody
export MUJOCO_GL=egl

ROUNDS=${ROUNDS:-4}; EPS=${EPS:-300}; EPOCHS0=${EPOCHS0:-30}; EPOCHS=${EPOCHS:-15}
BASE=${BASE:-expert_pp_se}
T_HIST=${T_HIST:-1}
HEAD=${HEAD:-mse}
PREFIX=${PREFIX:?set PREFIX, e.g. expert_pp_se_tdag}
TAG=${TAG:?set TAG, e.g. _x3t}
DAGGER_ARGS=${DAGGER_ARGS:---trigger state}
ENC2=${ENC2:-vision/runs/vis2_fusion_ep/best.pt}
EVAL_EPS=${EVAL_EPS:-50}
WORKERS=${WORKERS:-6}
REND_WORKERS=${REND_WORKERS:-2}         # render_encode_2cam workers: each loads the image encoder on the GPU (~5.7 GB)
DS=fr3_pick_gen/datasets
P="--pick_gen $HOME/cross_embody/fr3_pick_gen/scripts --scene_module build_scene --cam_name d435"
A="--ee_site tcp_site --cube object --table_geom table_top --width 768 --height 432"
if [ "$T_HIST" = 1 ]; then HAUG="--hist_drop 0 --hist_still 0"; else HAUG="--hist_drop 0.3 --hist_still 0.2"; fi
COMMON="--dataset $BASE --feat kp --coord xyz --tok_dir tokens2 --tokens obj_tokens --vis_source conf --hold_thr 0.75 \
 --use_tcp --anchor --anc_mm 150 --select anc --chunk 10 --dec_layers 2 --n_layers 10 --n_heads 8 --history_attn bi \
 --t_history $T_HIST $HAUG --tok_drop 0 --ns_prob 0.5 --near_w 4 --near_mm 50 --rot_deg_per_cm 2 \
 --pos_noise_mm 1 --tcp_noise_mm 2 --arm_noise_mm 0 --arm_noise_deg 0 --space tcp --head $HEAD \
 --gpu_mem_frac 0.3 --workers $WORKERS"

# ---------------- checks before hours of work ----------------
grep -q goal_tcp decision_core/dagger_pp_vision.py || { echo "dagger_pp_vision.py has no task-space support (goal_tcp)"; exit 1; }
grep -q tcp_from_offsets decision_core/vision_core.py || { echo "vision_core.py has no TCP flow head"; exit 1; }
grep -q ep_seed decision_core/eval_pp_vision.py || { echo "eval_pp_vision.py has no --ep_seed"; exit 1; }
python decision_core/train_pp_vision.py -h | grep -q -- "--space" || { echo "train_pp_vision.py has no --space"; exit 1; }

ckpt_of() { echo "checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42${TAG}$1.pt"; }
quick_eval() {
  [ "$EVAL_EPS" -gt 0 ] || return 0
  echo "---- eval FR3, dev seed 3 ($EVAL_EPS episodes): $1"
  python decision_core/eval_pp_vision.py $P $A --ckpt "$1" --test_scene --episodes "$EVAL_EPS" --seed 3 --ep_seed 2>&1 \
      | tee "logs/eval${TAG}$2.log" | grep -E "grasped episodes|==>" | tail -n 2 \
      || echo "!! eval of $1 failed (logs/eval${TAG}$2.log) -- continuing"
}

CUR=$(ckpt_of 0)
if ! grep -q "^\[done\]" "logs/train${TAG}0.log" 2>/dev/null; then
  echo "================ round 0: $EPOCHS0 epochs from scratch -> $CUR  ($(date '+%m-%d %H:%M'))"
  python decision_core/train_pp_vision.py $COMMON --max_epochs "$EPOCHS0" --tag "${TAG}0" 2>&1 \
      | tee "logs/train${TAG}0.log" | grep -E "^\[ep|ANCHORED|^\[done" || true
  [ -f "$CUR" ] || { echo "training did not write $CUR"; exit 1; }
  quick_eval "$CUR" 0
else
  echo "[skip] round 0 already trained: $CUR"
fi

for r in $(seq 1 "$ROUNDS"); do
  NAME=${PREFIX}${r}
  NEXT=$(ckpt_of "$r")
  if grep -q "^\[done\]" "logs/train${TAG}${r}.log" 2>/dev/null; then
    echo "[skip] round $r already trained: $NEXT"; CUR=$NEXT; continue
  fi
  echo "================ round $r: policy $CUR -> dataset $NAME  ($(date '+%m-%d %H:%M'))"
  if [ ! -f "$DS/$NAME/meta/info.json" ]; then
    rm -rf "$DS/$NAME"                                   # an interrupted collection starts clean
    python decision_core/dagger_pp_vision.py --ckpt "$CUR" --episodes "$EPS" --out_name "$NAME" \
        --seed $((100 + r)) $P $A $DAGGER_ARGS
  else
    echo "[skip] $NAME already collected"
  fi
  echo "---- precompute latents"
  python fr3_pick_gen/scripts/precompute_latents_pp.py --dataset "$NAME"
  echo "---- render + encode + triangulate (two cameras)"
  (cd vision && python render_encode_2cam.py --pick_gen $HOME/cross_embody/fr3_pick_gen/scripts --scene_module build_scene \
      --encoder "$HOME/cross_embody/$ENC2" --episodes "$HOME/cross_embody/$DS/$NAME/data/chunk-000" \
      --out "$HOME/cross_embody/$DS/$NAME/tokens2" --workers "$REND_WORKERS")
  echo "---- train $EPOCHS epochs"
  EXTRA=$(for i in $(seq 1 "$r"); do printf "%s%s " "$PREFIX" "$i"; done)
  python decision_core/train_pp_vision.py $COMMON --extra_dataset $EXTRA --init_vision "$CUR" \
      --max_epochs "$EPOCHS" --tag "${TAG}${r}" 2>&1 | tee "logs/train${TAG}${r}.log" | grep -E "ANCHORED|^\[done" | tail -n 2 || true
  [ -f "$NEXT" ] || { echo "training did not write $NEXT"; exit 1; }
  CUR=$NEXT
  quick_eval "$CUR" "$r"
done
echo "done. last policy: $CUR  ($(date '+%m-%d %H:%M'))"