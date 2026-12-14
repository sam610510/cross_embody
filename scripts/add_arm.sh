#!/usr/bin/env bash
# Add a new arm to the FR3-trained system -- ONE fixed procedure, nothing tuned in between, every step timed.
# The only manual input is the robots.yaml entry (and the ee_rotation that step 1b prints if the entry has none yet).
# Everything the new arm gets is written into folders of its own:
#
#   checkpoints/arms/<ARM><TAG>/      control layer v1   (encoder.pt, decoder.pt, manifest.json, logs)
#   checkpoints/arms/<ARM><TAG>d1/    v1 + self-improvement round 1
#   logs/add_arm_<ARM><TAG>_summary.txt   time per step + success rates
#
#   1. FK check        FK encoder (robots.yaml) == physics model in the scene (TCP, 20 random poses, < 2 mm)
#   1b orientation     ee_rotation matches the FR3 convention (< 2 deg)
#   2. Stage 2         encoder.pt  (train_stage2_posture.py, fixed recipe; read by the control layer)
#   2b Stage 2b        decoder.pt  (train_arm_posture_decoder.py: teacher = optimisation on THIS arm's own model,
#                                   student = MLP)
#   3. quick check     FR3 decision core unchanged, QUICK_EPS episodes on dev seed 3
#   4. self-improve    control-layer DAgger, one round: collect on seeds 5 6 (never 3 = dev, never 1 = test), the
#                      teacher relabels the states where the student needed the fallback, fine-tune -> <ARM><TAG>d1
#   5. eval            dev seed 3, 50 episodes: v1 and v1 + self-improvement
#   (6. test           TEST_EVAL=1 only: test seed 1, the final number -- run ONCE, never tune on it)
#
# Nothing here reads FR3 or new-arm demonstrations; the decision core and the image encoder are not touched.
#
#   cd ~/cross_embody; source env_x3.sh; tmux new -s newarm
#   ARM=kinova_gen3 TAG=_v5 bash scripts/add_arm.sh 2>&1 | tee logs/add_arm_kinova_gen3_v5.log
#
# Re-running is safe: finished steps are skipped (their time shows as "skipped").
set -eo pipefail
cd ~/cross_embody
CK_IN=${CK:-}                           # env_x3.sh sets its own CK: keep the one given on the command line
source env_x3.sh                        # $E = eval command with the scene flags
CK=$CK_IN
export MUJOCO_GL=egl
ARM=${ARM:?set ARM (robots.yaml entry), e.g. kinova_gen3}
TAG=${TAG:-_v5}
SEED=${SEED:-0}
CK=${CK:-checkpoints/decision_core_vision_xyz_tcp_K10_bi_l10_h8_s42_x3t4.pt}   # FR3 TCP vision core (frozen)
S2_FLAGS=${S2_FLAGS:---elbow_up --s_psi_deg 15 --posture_term keypoints}       # fixed Stage 2 recipe
DEC_FLAGS=${DEC_FLAGS:---tilt_max 30}                                          # fixed Stage 2b recipe
QUICK_EPS=${QUICK_EPS:-5}
DAG_SEEDS=${DAG_SEEDS:-"5 6"}            # self-improvement collection seeds
DAG_EPS=${DAG_EPS:-50}                   # episodes per collection seed
EVAL_EPS=${EVAL_EPS:-50}
SELF_IMPROVE=${SELF_IMPROVE:-1}
TEST_EVAL=${TEST_EVAL:-0}
AD=checkpoints/arms/${ARM}${TAG}
AD1=${AD}d1
SUM=logs/add_arm_${ARM}${TAG}_summary.txt
mkdir -p logs cache/decoder_dagger

declare -A T
ADD=0                                    # seconds spent ADDING the arm (steps 1-4, no evaluation)
now() { date +%s; }
fmt() { local s=$1; printf "%dh %02dm %02ds" $((s / 3600)) $((s % 3600 / 60)) $((s % 60)); }
rate() { grep "==>" "$1" 2>/dev/null | tail -1 | grep -oE "deg [0-9]+% \(" | awk '{print $2}'; }
grasp() { grep "==>" "$1" 2>/dev/null | tail -1 | grep -oE "grasp [0-9]+%" | awk '{print $2}'; }
T0=$(now)

# every arm needs its own home pose (elbow up, gripper down) in robots.yaml: the IK of Stage 2, the teacher and the
# control layer all start from it; without it they start at all-zero joints and land on elbow-down solutions
python -c "import yaml,sys; c=yaml.safe_load(open('configs/robots.yaml'))['$ARM']; sys.exit(0 if c.get('ik_seed') else 1)" \
  || { echo "!! robots.yaml entry $ARM has no ik_seed (the arm's home pose: elbow up, gripper pointing down) -- add it first"; exit 1; }
[ -f "$CK" ] || { echo "!! decision core not found: $CK"; exit 1; }
echo "==== add_arm  ARM=$ARM TAG=$TAG SEED=$SEED  core=$CK  stage2: $S2_FLAGS  stage2b: $DEC_FLAGS  $(date)"

# ================================================================== 1-2b: control layer v1
if [ -f "$AD/decoder.pt" ]; then
  echo "==== 1-2b [skip] $AD/decoder.pt exists"; T[v1]=skipped
else
  [ -e "$AD" ] && { echo "!! $AD exists without decoder.pt (an earlier run stopped half-way): rm -r $AD and re-run"; exit 1; }
  t=$(now); mkdir -p "$AD"

  echo "==== 1 FK check  $(date +%T)"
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

  echo "==== 1b orientation check (ee_rotation vs the FR3 convention)  $(date +%T)"
  python scripts/calib_ee_rotation.py --arm "$ARM" 2>&1 | tee "$AD/calib_ee_rotation.log" | grep -E "fr3\]|required|ee_rotation:"
  OFF=$(grep -oE "[0-9.]+ deg from the current entry" "$AD/calib_ee_rotation.log" | awk '{print $1}' | sort -g | head -1)
  [ -n "$OFF" ] || { echo "!! orientation check failed to run"; exit 1; }
  awk -v o="$OFF" 'BEGIN{exit !(o < 2.0)}' || {
    echo "!! ee_rotation is ${OFF} deg off the FR3 convention: put the printed ee_rotation (pads as named) into robots.yaml,"
    echo "   then: rm -r $AD and re-run"; exit 1; }

  echo "==== 2 Stage 2 encoder -> $AD/encoder.pt  $(date +%T)"
  python scripts/train_stage2_posture.py --robot "$ARM" --tag "$TAG" --seed "$SEED" --cache_tag "_s$SEED$TAG" $S2_FLAGS \
      --out "$AD/encoder.pt" 2>&1 | tee "$AD/stage2.log" | grep -vE "^\[?ep(och)? *[0-9]+" || true
  [ -f "$AD/encoder.pt" ] || { echo "!! Stage 2 produced no encoder.pt -- see $AD/stage2.log"; exit 1; }
  T[s2]=$(fmt $(( $(now) - t ))); t2=$(now)

  echo "==== 2b Stage 2b posture decoder -> $AD/decoder.pt  $(date +%T)"
  python scripts/train_arm_posture_decoder.py --arm "$ARM" --tag "$TAG" --seed "$SEED" $DEC_FLAGS \
      --out "$AD/decoder.pt" 2>&1 | tee "$AD/decoder.log" | grep -vE "^\[student ep|^\[teacher\] [0-9]+/|^\[part B\] [0-9]+/" || true
  [ -f "$AD/decoder.pt" ] || { echo "!! Stage 2b produced no decoder.pt -- see $AD/decoder.log"; exit 1; }
  T[s2b]=$(fmt $(( $(now) - t2 )))

  python - <<EOF
import json, subprocess, datetime
git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True).stdout.strip()
json.dump(dict(arm="$ARM", tag="$TAG", seed=$SEED, created=datetime.datetime.now().isoformat(timespec="seconds"),
               git_commit=git("rev-parse", "--short", "HEAD"), git_dirty=bool(git("status", "--porcelain", "--", "*.py")),
               decision_core="$CK", stage2_flags="$S2_FLAGS", stage2b_flags="$DEC_FLAGS", stage2b_kind="posture",
               fk_check_max_mm=float("${FK_MAX:-nan}"), ee_rotation_off_deg=float("$OFF"),
               files=dict(encoder="encoder.pt", decoder="decoder.pt")),
          open("$AD/manifest.json", "w"), indent=2)
print("manifest -> $AD/manifest.json")
EOF
  T[v1]=$(fmt $(( $(now) - t ))); ADD=$(( ADD + $(now) - t ))
fi

# ================================================================== 3: quick check
t=$(now); QL=$AD/eval_quick_s3.log
echo "==== 3 quick check: $QUICK_EPS episodes, dev seed 3  $(date +%T)"
$E --robot "$ARM" --arm_dir "$AD" --seed 3 --ep_seed --ckpt "$CK" --episodes "$QUICK_EPS" > "$QL" 2>&1 || true
grep -E "^  ep ?[0-9]+:" "$QL" | cut -c1-110 || true
grep -E "==>" "$QL" || { echo "!! quick check did not finish -- see $QL"; exit 1; }
T[quick]=$(fmt $(( $(now) - t )))

# ================================================================== 4-5: self-improvement round 1 + eval
if [ "$SELF_IMPROVE" = 1 ]; then
  t=$(now)
  if [ -f "$AD1/decoder.pt" ]; then
    echo "==== 4 [skip] $AD1/decoder.pt exists"; T[dag]=skipped
  else
    echo "==== 4a collect on $ARM with $AD (seeds $DAG_SEEDS, $DAG_EPS episodes each)  $(date +%T)"
    FILES=()
    for s in $DAG_SEEDS; do
      f=cache/decoder_dagger/${ARM}${TAG}_r1_s$s.pt; FILES+=("$f")
      [ -f "$f" ] && { echo "[skip] $f"; continue; }
      $E --robot "$ARM" --arm_dir "$AD" --seed "$s" --ep_seed --ckpt "$CK" --episodes "$DAG_EPS" --dump_states "$f" \
          > "$AD/collect_s$s.log" 2>&1 &
    done
    wait
    for s in $DAG_SEEDS; do grep -E "==>|\[dump\]" "$AD/collect_s$s.log" || true; done
    for f in "${FILES[@]}"; do [ -f "$f" ] || { echo "!! collection produced no $f"; exit 1; }; done

    echo "==== 4b relabel with the teacher + fine-tune the student -> $AD1  $(date +%T)"
    mkdir -p "$AD1"; cp "$AD/encoder.pt" "$AD/manifest.json" "$AD1/"
    python scripts/train_arm_posture_decoder.py --arm "$ARM" --tag "$TAG" --seed "$SEED" $DEC_FLAGS \
        --extra_states "${FILES[@]}" --init "$AD/decoder.pt" --out "$AD1/decoder.pt" 2>&1 \
        | tee "$AD1/decoder.log" | grep -vE "^\[student ep|^\[teacher\] [0-9]+/|^\[part B\] [0-9]+/|^\[extra\] [0-9]+/" || true
    [ -f "$AD1/decoder.pt" ] || { echo "!! fine-tune produced no decoder.pt -- see $AD1/decoder.log"; exit 1; }
    T[dag]=$(fmt $(( $(now) - t ))); ADD=$(( ADD + $(now) - t ))
  fi

  t=$(now)
  echo "==== 5 eval dev seed 3, $EVAL_EPS episodes: v1 vs v1 + self-improvement  $(date +%T)"
  for d in "$AD" "$AD1"; do
    [ -f "$d/eval_s3.log" ] && grep -q "==>" "$d/eval_s3.log" && continue
    $E --robot "$ARM" --arm_dir "$d" --seed 3 --ep_seed --ckpt "$CK" --episodes "$EVAL_EPS" > "$d/eval_s3.log" 2>&1 &
  done
  wait
  for d in "$AD" "$AD1"; do
    echo "== $(basename "$d")"; grep -E "==>|grasped episodes|posture continuity" "$d/eval_s3.log" || true
    grep -oE "decoder fallbacks [0-9]+" "$d/eval_s3.log" | awk '{e++; s+=$3} END {print "   fallback: "e+0" episodes, "s+0" steps"}'
  done
  T[eval]=$(fmt $(( $(now) - t )))
fi

# ================================================================== 6: test seed (optional, once)
if [ "$TEST_EVAL" = 1 ]; then
  BEST=$AD1; [ -f "$AD1/decoder.pt" ] || BEST=$AD
  echo "==== 6 TEST seed 1, $EVAL_EPS episodes with $BEST  $(date +%T)"
  $E --robot "$ARM" --arm_dir "$BEST" --seed 1 --ep_seed --ckpt "$CK" --episodes "$EVAL_EPS" > "$BEST/eval_test_s1.log" 2>&1
  grep -E "==>" "$BEST/eval_test_s1.log"
fi

# ================================================================== summary
{
  echo "new arm: $ARM   ($(date))"
  echo "core   : $CK (FR3 only, unchanged)"
  echo
  echo "step                                        time"
  echo "1-2b control layer v1 (total)               ${T[v1]}"
  echo "     of which 1-2 checks + Stage 2          ${T[s2]:--}"
  echo "     of which 2b posture decoder            ${T[s2b]:--}"
  echo "3    quick check ($QUICK_EPS episodes)              ${T[quick]}"
  echo "4    self-improvement round 1               ${T[dag]:--}"
  echo "5    eval 2 x $EVAL_EPS episodes                  ${T[eval]:--}"
  echo "     time to ADD the arm (1-2b + 4)         $(fmt $ADD)   (skipped steps count 0)"
  echo "     total incl. checks and evaluation      $(fmt $(( $(now) - T0 )))"
  echo
  echo "result (dev seed 3)                         grasp   success"
  echo "v1, quick check ($QUICK_EPS episodes)               $(grasp "$QL")     $(rate "$QL")"
  echo "v1, $EVAL_EPS episodes                             $(grasp "$AD/eval_s3.log")     $(rate "$AD/eval_s3.log")"
  echo "v1 + self-improvement, $EVAL_EPS episodes          $(grasp "$AD1/eval_s3.log")     $(rate "$AD1/eval_s3.log")"
  echo
  echo "manual steps: robots.yaml entry; ee_rotation pasted from step 1b (if it stopped there)"
} | tee "$SUM"
echo "==== done $(date)  summary -> $SUM"