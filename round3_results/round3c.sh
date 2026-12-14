#!/bin/bash
# Round 3 extra: resume v3 from 100k to 160k steps (same v2 params), then rollout + compare.
conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
cd ~/physical-ai26-course-project
ST=~/round3_status.txt
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $ST; }
say "RESUME_TRAIN start (100k -> 160k)"
( source .venv/bin/activate
  lerobot-train --config_path=outputs/train/diffusion_cup_v3/checkpoints/last/pretrained_model/train_config.json \
    --resume=true --steps=160000 --save_freq=50000 ) > ~/train3c.log 2>&1
rc=$?
[ "$rc" = 0 ] || { say "RESUME_TRAIN FAILED rc=$rc"; exit 1; }
say "RESUME_TRAIN DONE"
( source scripts/sim_env.sh
  python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
    --policy_checkpoint_path=outputs/train/diffusion_cup_v3/checkpoints/last/pretrained_model \
    --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 ) > ~/rollout3c.log 2>&1
rc=$?
log=$(ls -t outputs/rollout/*.jsonl | head -1)
ok=$(grep -c '"status": "succeeded"' $log)
say "ROLLOUT_160K DONE rc=$rc success=$ok/50 log=$log"
uv run python scripts/store.py compare --store stores/cup_stacking_v3 \
  --spec my_specs/object_pose.ttl --spec my_specs/image_augmentation.ttl \
  --rollout-log $log --format text > ~/compare3c.log 2>&1
say "ALL160 DONE"
