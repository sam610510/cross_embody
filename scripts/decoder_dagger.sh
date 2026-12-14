#!/usr/bin/env bash
# Control-layer DAgger for a new arm's posture decoder (no demonstrations, only the arm's own model):
#   1. collect : the full system runs on the arm (collection seeds, NOT the dev seed 3 / test seed 1); every step where
#                the student decoder needed the fallback (+ a few ordinary steps) is saved: intent, holding, grasp tilt,
#                current joints
#   2. relabel : the arm's teacher solves those states from the recorded joints; the student is fine-tuned on
#                its old training pairs + these
#   3. eval    : dev seed 3 (--ep_seed), same core -> compare with the arm folder it started from
#
#   cd ~/cross_embody; source env_x3.sh
#   ARM=kuka_iiwa14 FROM=_v5 ROUND=1 bash scripts/decoder_dagger.sh 2>&1 | tee logs/decoder_dagger_kuka_r1.log
set -eo pipefail
cd ~/cross_embody
source env_x3.sh
ARM=${ARM:-kuka_iiwa14}
FROM=${FROM:-_v5}                       # arm folder tag the round starts from (its decoder collects)
ROUND=${ROUND:-1}
CORE=${CORE:-checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_x3t4.pt}
SEEDS=${SEEDS:-"5 6"}                   # collection seeds (never 3 = dev, never 1 = test)
EPS=${EPS:-50}                          # episodes per collection seed
SRC=checkpoints/arms/${ARM}${FROM}
DST=checkpoints/arms/${ARM}${FROM}d${ROUND}
TRAIN_TAG=${TRAIN_TAG:-$FROM}           # tag of the original Stage 2b run (its teacher caches are reused)
[ -f "$SRC/decoder.pt" ] || { echo "missing $SRC/decoder.pt"; exit 1; }
[ -e "$DST" ] && { echo "$DST exists -- move it or use another ROUND"; exit 1; }
grep -q dump_states decision_core/new_arm.py || { echo "new_arm.py has no --dump_states"; exit 1; }
grep -q extra_states scripts/train_arm_posture_decoder.py || { echo "train_arm_posture_decoder.py has no --extra_states"; exit 1; }
mkdir -p cache/decoder_dagger

echo "==== 1. collect on $ARM with $SRC (seeds $SEEDS, $EPS episodes each)  $(date)"
FILES=()
for s in $SEEDS; do
  f=cache/decoder_dagger/${ARM}${FROM}_r${ROUND}_s$s.pt; FILES+=("$f")
  [ -f "$f" ] && { echo "[skip] $f"; continue; }
  $E --robot "$ARM" --arm_dir "$SRC" --seed "$s" --ep_seed --ckpt "$CORE" --episodes "$EPS" --dump_states "$f" \
      > logs/decoder_dagger_${ARM}${FROM}_r${ROUND}_s$s.log 2>&1 &
done
wait
for s in $SEEDS; do grep -E "==>|\[dump\]" logs/decoder_dagger_${ARM}${FROM}_r${ROUND}_s$s.log || true; done

echo "==== 2. relabel with the teacher + fine-tune the student -> $DST  $(date)"
mkdir -p "$DST"; cp "$SRC/encoder.pt" "$DST/"; [ -f "$SRC/manifest.json" ] && cp "$SRC/manifest.json" "$DST/"
FL=$(grep -oE -- "--tilt_max [0-9.]+" "$SRC/manifest.json" 2>/dev/null || echo "--tilt_max 30")
python scripts/train_arm_posture_decoder.py --arm "$ARM" --tag "$TRAIN_TAG" --seed 0 $FL \
    --extra_states "${FILES[@]}" --init "$SRC/decoder.pt" --out "$DST/decoder.pt" 2>&1 \
    | tee "$DST/decoder.log" | grep -vE "^\[student ep|^\[teacher\] [0-9]+/|^\[part B\] [0-9]+/|^\[extra\] [0-9]+/"

echo "==== 3. eval dev seed 3: $SRC vs $DST  $(date)"
for d in "$SRC" "$DST"; do
  n=$(basename "$d")
  $E --robot "$ARM" --arm_dir "$d" --seed 3 --ep_seed --ckpt "$CORE" > logs/s3_${n}_dd.log 2>&1 &
done
wait
for d in "$SRC" "$DST"; do
  n=$(basename "$d"); echo "== $n"
  grep -E "==>|grasped episodes|posture continuity" logs/s3_${n}_dd.log
  grep -oE "decoder fallbacks [0-9]+" logs/s3_${n}_dd.log | awk '{e++; s+=$3} END {print "   fallback: "e+0" episodes, "s+0" steps"}'
done
echo "==== done $(date)"