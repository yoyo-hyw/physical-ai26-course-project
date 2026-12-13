#!/bin/bash
conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH
export PYTHONUNBUFFERED=1
cd ~/physical-ai26-course-project
source .venv/bin/activate
lerobot-train --dataset.repo_id=YoyoWu/cup_stacking_v2 --dataset.root=datasets/YoyoWu/cup_stacking_v2 \
  --policy.type=diffusion --policy.device=cuda \
  --output_dir=outputs/train/diffusion_cup_v2 --job_name=diffusion_cup_v2 \
  --wandb.enable=true --policy.repo_id=YoyoWu/diffusion_cup_v2 \
  --steps=60000 --save_freq=20000 --log_freq=100 2>&1 | tee ~/train2.log
echo "TRAIN_EXIT=${PIPESTATUS[0]}" | tee -a ~/train2.log
