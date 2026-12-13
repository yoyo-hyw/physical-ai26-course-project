#!/bin/bash
conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH
export PYTHONUNBUFFERED=1
cd ~/physical-ai26-course-project
source scripts/sim_env.sh
python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion --policy_checkpoint_path=outputs/train/diffusion_cup_v1_60k/checkpoints/last/pretrained_model --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 2>&1 | tee ~/rollout_v1_60k.log
echo "ROLLOUT_EXIT=${PIPESTATUS[0]}" | tee -a ~/rollout_v1_60k.log
