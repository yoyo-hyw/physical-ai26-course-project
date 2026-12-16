#!/bin/bash
# Round 2b: retrain Diffusion on the v2 dataset with the exact round 3 recipe
# (100k from scratch, then --resume to 160k; same flags as round3_results/round3b.sh and round3c.sh),
# then roll out v2 160k, v2 100k and v1 60k with the damping-fixed code (b33f594 or later).
# Progress in ~/round2b_status.txt. Each stage is skipped when its DONE marker exists, so the script
# can be re-run after an interruption.
conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
cd ~/physical-ai26-course-project
ST=~/round2b_status.txt
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $ST; }
J=diffusion_cup_v2_160k
OUT=outputs/train/$J
HF=$PWD/.venv/bin/hf
SPECS="--spec my_specs/object_pose.ttl --spec my_specs/image_augmentation.ttl"

# rollout NAME CHECKPOINT STORE
rollout() {
  if grep -q "ROLLOUT_$1 DONE" $ST; then return; fi
  say "ROLLOUT_$1 start"
  before=$(ls outputs/rollout/*.jsonl 2>/dev/null | wc -l)
  ( source scripts/sim_env.sh
    python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
      --policy_checkpoint_path=$2 \
      --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 ) > ~/rollout_$1.log 2>&1
  rc=$?
  after=$(ls outputs/rollout/*.jsonl 2>/dev/null | wc -l)
  if [ "$after" -le "$before" ]; then say "ROLLOUT_$1 FAILED rc=$rc (no new jsonl)"; return; fi
  log=$(ls -t outputs/rollout/*.jsonl | head -1)
  ok=$(grep -c '"status": "succeeded"' $log)
  say "ROLLOUT_$1 DONE rc=$rc success=$ok/50 log=$log"
  uv run python scripts/store.py compare --store $3 $SPECS --rollout-log $log --format text > ~/compare_$1.log 2>&1
  say "COMPARE_$1 done (see ~/compare_$1.log)"
}

# `run_v2_160k.sh v1only` runs just the v1 60k rollout (started alongside training to check the rollout path early).
if [ "$1" = v1only ]; then rollout v1_60k checkpoints/diffusion_cup_v1_60k stores/cup_stacking_v1; exit; fi

if ! grep -q "TRAIN100K DONE" $ST 2>/dev/null; then
  say "TRAIN100K start"
  rm -rf $OUT
  ( source .venv/bin/activate
    lerobot-train --dataset.repo_id=YoyoWu/cup_stacking_v2 --dataset.root=datasets/YoyoWu/cup_stacking_v2 \
      --policy.type=diffusion --policy.device=cuda \
      --policy.repo_id=YoyoWu/$J --policy.push_to_hub=true \
      --batch_size=8 --num_workers=8 --steps=100000 --save_freq=50000 --log_freq=200 \
      --output_dir=$OUT --job_name=$J --wandb.enable=true ) > ~/train_v2_100k.log 2>&1
  rc=$?
  [ "$rc" = 0 ] || { say "TRAIN100K FAILED rc=$rc"; exit 1; }
  say "TRAIN100K DONE"
fi

if ! grep -q "UPLOAD100K DONE" $ST; then
  .venv/bin/python - > ~/upload_v2_100k.log 2>&1 <<EOF
from huggingface_hub import HfApi
a = HfApi()
a.create_branch("YoyoWu/$J", branch="step-100000", exist_ok=True)
info = a.upload_folder(repo_id="YoyoWu/$J", folder_path="$OUT/checkpoints/100000/pretrained_model",
                       revision="step-100000", commit_message="Diffusion v2 checkpoint at 100000 steps (round 2b)")
print("UPLOADED", info.oid)
EOF
  if [ $? = 0 ]; then say "UPLOAD100K DONE $(grep UPLOADED ~/upload_v2_100k.log)"
  else say "UPLOAD100K FAILED (continuing, upload by hand later)"; fi
fi

if ! grep -q "TRAIN160K DONE" $ST; then
  say "TRAIN160K start (resume 100k -> 160k)"
  ( source .venv/bin/activate
    lerobot-train --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json \
      --resume=true --steps=160000 --save_freq=50000 ) > ~/train_v2_160k.log 2>&1
  rc=$?
  [ "$rc" = 0 ] || { say "TRAIN160K FAILED rc=$rc"; exit 1; }
  say "TRAIN160K DONE"
fi

rollout v2_160k $OUT/checkpoints/last/pretrained_model stores/cup_stacking_v2
rollout v2_100k $OUT/checkpoints/100000/pretrained_model stores/cup_stacking_v2
rollout v1_60k checkpoints/diffusion_cup_v1_60k stores/cup_stacking_v1
say "ALL DONE"
