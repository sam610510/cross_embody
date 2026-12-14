#!/usr/bin/env bash
# Commit and push ONLY code (.py / .sh / .yaml / .gitignore). Stops if anything else is staged.
#   cd ~/cross_embody && bash push_code.sh "commit message"
set -e
cd ~/cross_embody
MSG=${1:-"Main pipeline code after cleanup; ignore data and results"}

if ! grep -q "^vision/data/" .gitignore; then
cat >> .gitignore <<'EOF'

# ---- data / results: never in git ----
archive/
recovered/
cache/
checkpoints/
logs/
validation_out/
videos/
results/
camera_check/
fr3_pick_gen/datasets/
vision/data/
vision/runs/
decision_core/rollout_videos/
decision_core/sweep_results/
*.log
*.log~
*.png
*.jpg
*.mp4
*.pt
*.npz
*.parquet
MJMODEL.TXT
MUJOCO_LOG.TXT
EOF
echo "[push_code] .gitignore updated"
fi

git reset -q
for pat in .gitignore env_x3.sh configs/robots.yaml decision_core/*.py decision_core/*.sh scripts/*.py scripts/*.sh \
           vision/*.py fr3_pick_gen/scripts/*.py fk_encoder/*.py; do
  [ -e "$pat" ] && git add "$pat"
done
N=$(git diff --cached --name-only | wc -l)
echo "[push_code] staged: $N files"
BAD=$(git diff --cached --name-only | grep -vE '\.(py|sh|yaml)$|^\.gitignore$' || true)
if [ -n "$BAD" ]; then
  echo "[push_code] !! non-code files staged -- nothing committed:"; echo "$BAD" | head -20
  git reset -q; exit 1
fi
if [ "$N" -eq 0 ]; then echo "[push_code] nothing to commit"; exit 0; fi
git diff --cached --name-only | sed 's/^/   /'
git commit -q -m "$MSG"
git push
git log --oneline -1