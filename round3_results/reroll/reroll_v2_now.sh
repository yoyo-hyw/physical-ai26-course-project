#!/bin/bash
# Owner 2026-12-14: if v3 160k is good (>=45/50), skip v3 100k but still re-rollout v2 60k to compare.
# round4_rerollout.sh already runs v2 + v3 100k when 160k < 45/50, so this only acts when 160k >= 45.
cd ~/physical-ai26-course-project
say() { echo "$(date -u +%FT%TZ) $*" >> ~/round3_status.txt; }
true
ok=99
if [ -n "$ok" ] && [ "$ok" -ge 45 ]; then
  say "V2 download start (owner rerun)"
  /home/glows/physical-ai26-course-project/.venv/bin/hf download YoyoWu/diffusion_cup_v2 --local-dir ~/models/diffusion_cup_v2 > ~/v2_download.log 2>&1 || { say "V2 download FAILED"; exit 1; }
  say "REROLL_v2_60k start ckpt=~/models/diffusion_cup_v2"
  ( source scripts/sim_env.sh
    python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
      --policy_checkpoint_path=$HOME/models/diffusion_cup_v2 \
      --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 ) > ~/reroll_v2_60k.log 2>&1
  rc=$?
  log=$(ls -t outputs/rollout/*.jsonl | head -1)
  say "REROLL_v2_60k DONE rc=$rc success=$(grep -c '"status": "succeeded"' $log)/50 log=$log"
fi
say "REROLL V2FOLLOWUP DONE"
