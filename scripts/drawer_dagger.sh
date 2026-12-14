#!/usr/bin/env bash
# DRAWER task: DAgger rounds for the vision decision core (object set handle / cube / tape, task space).
#
# round r (r = START_ROUND .. ROUNDS), starting from the core of round r-1 (round 0 = demos only, drw1):
#   1. collect   eval_drawer.py --mode dagger  -> datasets/expert_drawer_dag<r>   (the expert intervenes)
#   2. latents   precompute_latents_pp.py      -> expert_drawer_dag<r>/data_latent
#   3. tokens    render_encode_2cam.py         -> expert_drawer_dag<r>/tokens2   (same encoder, --vis_gate 0.5)
#   4. train     base demos + ALL DAgger rounds so far, initialised from the previous core   -> _drw<r+1>
#   5. eval      eval_drawer.py, 50 episodes, test seed 1 (strict: 10 mm + yaw < 10 deg)
# Every step is skipped if its output already exists, so the script can be re-run after an interruption.
#
#   cd ~/cross_embody
#   nohup bash scripts/drawer_dagger.sh > logs/drawer_dag/run.log 2>&1 &
#   ROUNDS=4 START_ROUND=3 bash scripts/drawer_dagger.sh          # continue later
#   grep -h "success\|loose" logs/drawer_dag/eval_*.log            # results per round
set -euo pipefail
cd ~/cross_embody

ROUNDS=${ROUNDS:-3}
START_ROUND=${START_ROUND:-1}
ENC=${ENC:-vision/runs/visdr/best.pt}
BASE=${BASE:-expert_drawer_v1}
EP_DAG=${EP_DAG:-100}          # DAgger episodes per round
EP_EVAL=${EP_EVAL:-50}
EVAL_SEED=${EVAL_SEED:-1}
EPOCHS=${EPOCHS:-20}           # fine-tuning epochs per round
GPU_FRAC=${GPU_FRAC:-0.3}
DAG_ARGS=${DAG_ARGS:-}         # extra flags for the collection, e.g. "--dag_trigger both"
CKPT() { echo "checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_drw$1.pt"; }   # drw1 = round 0
LOG=logs/drawer_dag; mkdir -p $LOG
export TASK=drawer MUJOCO_GL=egl

ARCH="--coord xyz --tok_dir tokens2 --objs handle,cube,tape --cube_yaw --anchor --space tcp --posture_head --use_tcp
      --t_history 2 --n_layers 10 --n_heads 8 --chunk 10 --ns_prob 0 --hist_drop 0.3 --hist_still 0.2"

[ -f "$(CKPT 1)" ] || { echo "missing $(CKPT 1) (round 0 = demos only)"; exit 1; }
if [ ! -f $LOG/eval_drw1.log ]; then
  echo "[round 0] eval $(CKPT 1)"
  python -u decision_core/eval_drawer.py --ckpt "$(CKPT 1)" --encoder $ENC --episodes $EP_EVAL --seed $EVAL_SEED \
    --gpu_mem_frac $GPU_FRAC > $LOG/eval_drw1.log 2>&1
fi
grep -h "success\|loose" $LOG/eval_drw1.log | sed 's/^/[round 0] /' || true

for r in $(seq $START_ROUND $ROUNDS); do
  PREV=$(CKPT $r); NEW=$(CKPT $((r + 1))); OUT=expert_drawer_dag$r
  DS=fr3_pick_gen/datasets/$OUT
  echo "================ round $r: $PREV -> $NEW  ($(date +%H:%M))"
  [ -f "$PREV" ] || { echo "missing $PREV"; exit 1; }

  # 1. collect
  if [ -z "$(ls $DS/data/chunk-000/episode_*.parquet 2>/dev/null)" ]; then
    echo "[round $r] 1/5 DAgger collection: $EP_DAG episodes -> $OUT"
    python -u decision_core/eval_drawer.py --ckpt "$PREV" --encoder $ENC --mode dagger --episodes $EP_DAG \
      --seed $((10 + r)) --out $OUT --gpu_mem_frac $GPU_FRAC $DAG_ARGS > $LOG/collect_dag$r.log 2>&1
  fi
  echo "[round $r]   $(ls $DS/data/chunk-000/episode_*.parquet | wc -l) episodes kept | $(tail -4 $LOG/collect_dag$r.log | grep -m1 success || true)"

  # 2. latents
  if [ -z "$(ls $DS/data_latent/chunk-000/episode_*.parquet 2>/dev/null)" ]; then
    echo "[round $r] 2/5 latents"
    python fr3_pick_gen/scripts/precompute_latents_pp.py --dataset $OUT > $LOG/latent_dag$r.log 2>&1
  fi

  # 3. tokens (same encoder and visibility gate as the base demos)
  N_EP=$(ls $DS/data/chunk-000/episode_*.parquet | wc -l)
  N_TOK=$(ls $DS/tokens2/ep_*.npz 2>/dev/null | wc -l || true)
  if [ "$N_TOK" -lt "$N_EP" ]; then
    echo "[round $r] 3/5 tokens ($N_EP episodes)"
    (cd vision && python render_encode_2cam.py \
      --pick_gen $HOME/cross_embody/fr3_pick_gen/scripts --scene_module build_scene --handle drawer_handle \
      --encoder runs/visdr/best.pt --vis_gate 0.5 \
      --episodes ~/cross_embody/$DS/data/chunk-000 --out ~/cross_embody/$DS/tokens2 --workers 4) \
      > $LOG/tokens_dag$r.log 2>&1
  fi
  grep -h "summary" $LOG/tokens_dag$r.log 2>/dev/null | sed "s/^/[round $r]   /" || true

  # 4. train: base demos + every DAgger round so far, from the previous core
  if [ ! -f "$NEW" ]; then
    EXTRA=$(for i in $(seq 1 $r); do echo -n "expert_drawer_dag$i "; done)
    echo "[round $r] 4/5 train $NEW  (extra: $EXTRA)"
    python -u decision_core/train_pp_vision.py --dataset $BASE --extra_dataset $EXTRA $ARCH \
      --init_vision "$PREV" --max_epochs $EPOCHS --select ${SELECT:-anc} --seed 42 --gpu_mem_frac $GPU_FRAC \
      --tag _drw$((r + 1)) > $LOG/train_drw$((r + 1)).log 2>&1
  fi
  grep -h "\[extra dataset\]" $LOG/train_drw$((r + 1)).log | sed "s/^/[round $r]   /" || true

  # 5. eval
  if [ ! -f $LOG/eval_drw$((r + 1)).log ] || ! grep -q "success" $LOG/eval_drw$((r + 1)).log; then
    echo "[round $r] 5/5 eval $NEW"
    python -u decision_core/eval_drawer.py --ckpt "$NEW" --encoder $ENC --episodes $EP_EVAL --seed $EVAL_SEED \
      --gpu_mem_frac $GPU_FRAC > $LOG/eval_drw$((r + 1)).log 2>&1
  fi
  grep -h "success\|loose\|causes" $LOG/eval_drw$((r + 1)).log | sed "s/^/[round $r] /" || true
done
echo "done ($(date +%H:%M)). Per round: grep -h 'success\|loose' $LOG/eval_drw*.log"