#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=datasets/YoyoWu/cup_stacking_v3
out=outputs/train/diffusion_cup_v4b
echo "b0a803d35ebcc339b6ae83aa1fb41c1405665e55d83a257ccd628524c9ca0e8d  $data/data/chunk-000/file-000.parquet" | sha256sum -c -
case "$1" in
 smoke|first)
 steps=100000
 if [[ "$1" == smoke ]]; then steps=200; out="${out}_smoke"; fi
 python "$here/sampler_b.py" --dataset.repo_id=YoyoWu/cup_stacking_v3 --dataset.root="$data" --policy.type=diffusion --policy.device=cuda --policy.repo_id=local/diffusion_cup_v4b --policy.push_to_hub=false --batch_size=8 --num_workers=8 --seed=1000 --steps="$steps" --save_freq=50000 --log_freq=100 --output_dir="$out" --wandb.enable=false ;;
 resume)
 python "$here/sampler_b.py" --config_path="$out/checkpoints/100000/pretrained_model/train_config.json" --resume=true --steps=160000 --save_freq=50000 ;;
 *) exit 2 ;;
esac
