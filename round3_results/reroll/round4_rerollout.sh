#!/bin/bash
# Re-rollout existing models with upstream fix (joint damping 10 in rollout, matching data collection).
# Order: v3 160k; if < 45/50, then v2 60k and v3 100k. Same eval settings as before (seed 42, 50 rounds, 4 envs).
cd ~/physical-ai26-course-project
say() { echo "$(date -u +%FT%TZ) $*" >> ~/round3_status.txt; }

roll() {  # name ckpt
  local name=$1 ckpt=$2
  say "REROLL_$name start ckpt=$ckpt"
  ( source scripts/sim_env.sh
    python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
      --policy_checkpoint_path=$ckpt \
      --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 ) > ~/reroll_$name.log 2>&1
  local rc=$?
  local log=$(ls -t outputs/rollout/*.jsonl | head -1)
  OK=$(grep -c '"status": "succeeded"' $log)
  say "REROLL_$name DONE rc=$rc success=$OK/50 log=$log"
}

roll v3_160k outputs/train/diffusion_cup_v3/checkpoints/160000/pretrained_model
if [ "$OK" -lt 45 ]; then
  say "V2 download start"
  hf download YoyoWu/diffusion_cup_v2 --local-dir ~/models/diffusion_cup_v2 > ~/v2_download.log 2>&1 \
    && roll v2_60k ~/models/diffusion_cup_v2 || say "V2 download FAILED"
  roll v3_100k outputs/train/diffusion_cup_v3/checkpoints/100000/pretrained_model
fi
say "REROLL ALL DONE"
