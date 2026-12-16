conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
cd ~/physical-ai26-course-project
source scripts/sim_env.sh
python -u scripts/diag_rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion   --policy_checkpoint_path=checkpoints/diffusion_cup_v3   --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 > ~/diag_v3.log 2>&1
echo "DIAG_EXIT=$?" >> ~/diag_v3.log
