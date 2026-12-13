#!/bin/bash
conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH
export PYTHONUNBUFFERED=1
cd ~/physical-ai26-course-project
source .venv/bin/activate
lerobot-train --dataset.repo_id=YoyoWu/cup_stacking_v1 --dataset.root=datasets/YoyoWu/cup_stacking_v1 \
  --policy.type=diffusion --policy.device=cuda \
  --output_dir=outputs/train/diffusion_cup_v1_60k --job_name=diffusion_cup_v1_60k \
  --wandb.enable=true --policy.repo_id=YoyoWu/diffusion_cup_v1_60k \
  --steps=60000 --save_freq=20000 --log_freq=100 2>&1 | tee ~/train_v1_60k.log
rc=${PIPESTATUS[0]}
echo "TRAIN_EXIT=$rc" | tee -a ~/train_v1_60k.log
deactivate
[ $rc -eq 0 ] && bash -i ~/rollout_v1_60k.sh
