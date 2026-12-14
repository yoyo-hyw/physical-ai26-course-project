#!/bin/bash
# Round 3 pipeline: record v3 -> upload -> train -> rollout -> compare. Progress in ~/round3_status.txt.
# Each stage is skipped when its DONE marker exists, so the script can be re-run after an interruption.
conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
R=~/physical-ai26-course-project
cd $R
ST=~/round3_status.txt
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $ST; }

if ! grep -q "RECORD DONE" $ST 2>/dev/null; then
  say "RECORD start"
  ( source scripts/sim_env.sh
    python -u scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 \
      --num_demos ${NUM_DEMOS:-300} --num_envs 4 --seed 3 \
      --device cuda --enable_cameras --headless \
      --record --use_lerobot_recorder --lerobot_dataset_repo_id YoyoWu/cup_stacking_v3 ) > ~/record3.log 2>&1
  rc=$?
  n=$(grep -o '"total_episodes": *[0-9]*' datasets/YoyoWu/cup_stacking_v3/meta/info.json | grep -o '[0-9]*$')
  [ "$rc" = 0 ] && [ -n "$n" ] || { say "RECORD FAILED rc=$rc episodes=$n"; exit 1; }
  say "RECORD DONE episodes=$n"
fi

if ! grep -q "UPLOAD_DATA DONE" $ST; then
  .venv/bin/hf upload YoyoWu/cup_stacking_v3 datasets/YoyoWu/cup_stacking_v3 --repo-type dataset > ~/upload3.log 2>&1 \
    && say "UPLOAD_DATA DONE" || say "UPLOAD_DATA FAILED (continuing)"
  uv run python scripts/store.py ingest --dataset datasets/YoyoWu/cup_stacking_v3 > ~/verify3.log 2>&1
  uv run python scripts/store.py verify --store stores/cup_stacking_v3 \
    --spec my_specs/object_pose.ttl --spec my_specs/image_augmentation.ttl --format text >> ~/verify3.log 2>&1
  say "VERIFY done (see ~/verify3.log)"
fi

if ! grep -q "TRAIN DONE" $ST; then
  say "TRAIN start"
  rm -rf outputs/train/diffusion_cup_v3
  ( source .venv/bin/activate
    lerobot-train --dataset.repo_id=YoyoWu/cup_stacking_v3 --dataset.root=datasets/YoyoWu/cup_stacking_v3 \
      --policy.type=diffusion --policy.device=cuda \
      --policy.repo_id=YoyoWu/diffusion_cup_v3 --policy.push_to_hub=true \
      --batch_size=8 --num_workers=8 --steps=${TRAIN_STEPS:-100000} --save_freq=50000 --log_freq=200 \
      --output_dir=outputs/train/diffusion_cup_v3 --job_name=diffusion_cup_v3 --wandb.enable=true ) > ~/train3.log 2>&1
  rc=$?
  [ "$rc" = 0 ] || { say "TRAIN FAILED rc=$rc"; exit 1; }
  say "TRAIN DONE"
fi

if ! grep -q "ROLLOUT DONE" $ST; then
  say "ROLLOUT start"
  ( source scripts/sim_env.sh
    python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
      --policy_checkpoint_path=outputs/train/diffusion_cup_v3/checkpoints/last/pretrained_model \
      --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 ) > ~/rollout3.log 2>&1
  rc=$?
  log=$(ls -t outputs/rollout/*.jsonl | head -1)
  ok=$(grep -c '"status": "succeeded"' $log)
  say "ROLLOUT DONE rc=$rc success=$ok/50 log=$log"
  uv run python scripts/store.py compare --store stores/cup_stacking_v3 \
    --spec my_specs/object_pose.ttl --spec my_specs/image_augmentation.ttl \
    --rollout-log $log --format text > ~/compare3.log 2>&1
  say "COMPARE done (see ~/compare3.log)"
fi
say "ALL DONE"
