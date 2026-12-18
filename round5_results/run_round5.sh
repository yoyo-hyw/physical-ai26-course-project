#!/bin/bash
# Round 5: multi-seed evaluation (experiment A), action horizon 4 (experiment B), best model, rollout
# screenshots and coverage figures. No training. Run from a machine made from physical-ai-group3-snapshot-1:
#   bash ~/round5/run_round5.sh        (inside tmux; safe to re-run, finished stages are skipped)
# Progress in ~/round5_status.txt, results in ~/round5/out/.
#
#   1. git pull, download 6 checkpoints (pinned revisions, no training_state) and the v1/v2/v3 dataset tables
#   2. A: v3_160k v4b_160k v3_100k v4b_100k v2_100k v2_160k x seeds 1 2 3 (seed 42 exists from earlier rounds)
#   3. B: v3_160k with --policy_action_horizon=4 x seeds 42 1 2 3
#   4. summarize.py: per-seed and pooled success, 95% CI, paired comparisons, best model -> out/summary/
#   5. best model, seed 42, first 12 episodes, saving camera frames -> out/shots/
#   6. compare figures for every rollout log, verify figures for every dataset -> out/compare*/ out/verify/
# Each rollout is followed by its compare (seconds, CPU only).
conda deactivate 2>/dev/null || true
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
cd ~/physical-ai26-course-project || exit 1
R5=~/round5
OUT=$R5/out
ST=~/round5_status.txt
CK=checkpoints/r5
HF=$PWD/.venv/bin/hf
SPECS="--spec my_specs/object_pose.ttl --spec my_specs/image_augmentation.ttl"
mkdir -p $OUT/rollout $OUT/logs $OUT/compare $OUT/compare_figs $OUT/verify $OUT/shots $CK
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $ST; }
done_() { grep -q "^[^ ]* $1 DONE" $ST 2>/dev/null; }

# ---------- 1. setup ----------
if ! done_ SETUP; then
  say "SETUP start"
  git pull --ff-only origin main > $OUT/logs/git_pull.log 2>&1
  git merge-base --is-ancestor 1b45b2c HEAD || { say "SETUP FAILED: repo is not at 1b45b2c or later"; exit 1; }

  # NAME REPO REVISION
  dl() {
    $HF download "$2" --revision "$3" --local-dir $CK/$1 \
      --exclude "training_state/*" "*/training_state/*" >> $OUT/logs/download.log 2>&1 \
      || { say "SETUP FAILED: download $1"; exit 1; }
  }
  dl v2_100k YoyoWu/diffusion_cup_v2_160k 7af03c66cb8f756bf86bc074d14ea1330948371c
  dl v2_160k YoyoWu/diffusion_cup_v2_160k 17854e6d7167554d8eefe61ca362e5db0a9e367f
  dl v3_100k YoyoWu/diffusion_cup_v3      8afb40da2e9669e5bf8867b06bc1ac314790529c
  dl v3_160k YoyoWu/diffusion_cup_v3      55d3bbe3060c73cac71b33e1afe8dc8d4c02d5ef
  dl v4b     YoyoWu/diffusion_cup_v4b     d007fbf36549fa87e1db0b4eee75df5dfd37ba60
  for d in v2_100k v2_160k v3_100k v3_160k v4b v4b/checkpoint-100000; do
    [ -f $CK/$d/model.safetensors ] && [ -f $CK/$d/config.json ] || { say "SETUP FAILED: $CK/$d incomplete"; exit 1; }
  done

  # Dataset tables only (meta + parquet): enough for ingest, verify and compare, no videos.
  # NAME REVISION EPISODES
  ds() {
    $HF download YoyoWu/cup_stacking_$1 --repo-type dataset --revision "$2" --include "meta/*" "data/*" \
      --local-dir datasets/YoyoWu/cup_stacking_$1 >> $OUT/logs/download.log 2>&1 \
      || { say "SETUP FAILED: dataset $1"; exit 1; }
    n=$(grep -o '"total_episodes": *[0-9]*' datasets/YoyoWu/cup_stacking_$1/meta/info.json | grep -o '[0-9]*$')
    [ "$n" = "$3" ] || { say "SETUP FAILED: dataset $1 has $n episodes, expected $3"; exit 1; }
    uv run python scripts/store.py ingest --dataset datasets/YoyoWu/cup_stacking_$1 >> $OUT/logs/ingest.log 2>&1 \
      || { say "SETUP FAILED: ingest $1"; exit 1; }
  }
  ds v1 384eea449e202a542981eb4b300740b195ee5d2b 70
  ds v2 2d94c7c9293d1845c7caae49c8864384df46b659 105
  ds v3 e7d9b1d8fe1e977c32768219e209bf7bb7cda5e0 282

  .venv/bin/python $R5/make_shot_rollout.py scripts/rollout.py ~/shot_rollout.py > $OUT/logs/make_shot.log 2>&1 \
    || { say "SETUP FAILED: make_shot_rollout"; exit 1; }
  say "SETUP DONE head=$(git rev-parse --short HEAD)"
fi

ckpt_of() {
  case $1 in
    v4b_160k) echo $CK/v4b ;;
    v4b_100k) echo $CK/v4b/checkpoint-100000 ;;
    *_h4)     echo $CK/${1%_h4} ;;
    *)        echo $CK/$1 ;;
  esac
}
store_of() {
  case $1 in
    v1_*) echo stores/cup_stacking_v1 ;;
    v2_*) echo stores/cup_stacking_v2 ;;
    *)    echo stores/cup_stacking_v3 ;;   # v3 and V4B (V4B trains on the v3 dataset)
  esac
}

# compare RUN (RUN = NAME_sSEED, log in $OUT/rollout/RUN.jsonl)
compare() {
  local name=${1%_s*}
  rm -rf $(store_of $name)/figures/compare
  uv run python scripts/store.py compare --store $(store_of $name) $SPECS \
    --rollout-log $OUT/rollout/$1.jsonl --format text > $OUT/compare/$1.log 2>&1
  mkdir -p $OUT/compare_figs/$1
  cp $(store_of $name)/figures/compare/*.png $OUT/compare_figs/$1/ 2>/dev/null
  echo "$(grep -m1 'In distribution' -A1 $OUT/compare/$1.log | tr -s ' ' | tr '\n' ' ')"
}

# roll NAME SEED [HORIZON]
roll() {
  local run=$1_s$2 ckpt extra="" try ok n log before t0
  done_ ROLL_$run && return
  ckpt=$(ckpt_of $1)
  [ -n "$3" ] && extra="--policy_action_horizon=$3"
  for try in 1 2; do
    say "ROLL_$run start (try $try) ckpt=$ckpt $extra"
    t0=$(date +%s)
    before=$(ls outputs/rollout/*.jsonl 2>/dev/null | wc -l)
    ( source scripts/sim_env.sh
      python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
        --policy_checkpoint_path=$ckpt $extra \
        --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=$2 ) > $OUT/logs/rollout_$run.log 2>&1
    rc=$?
    log=$(ls -t outputs/rollout/*.jsonl 2>/dev/null | head -1)
    n=0
    if [ "$(ls outputs/rollout/*.jsonl 2>/dev/null | wc -l)" -gt "$before" ]; then
      n=$(grep -c '"type": "episode"' $log)
    fi
    if [ "$n" = 50 ]; then
      cp $log $OUT/rollout/$run.jsonl
      ok=$(grep -c '"status": "succeeded"' $log)
      cov=$(compare $run)
      say "ROLL_$run DONE rc=$rc success=$ok/50 min=$(( ($(date +%s) - t0) / 60 )) log=$log | $cov"
      return
    fi
    say "ROLL_$run FAILED rc=$rc episodes=$n (try $try)"
  done
}

# ---------- 2. experiment A ----------
for s in 1 2 3; do
  for m in v3_160k v4b_160k v3_100k v4b_100k v2_100k v2_160k; do roll $m $s; done
done
# ---------- 3. experiment B ----------
for s in 42 1 2 3; do roll v3_160k_h4 $s 4; done

# ---------- seed 42 logs from earlier rounds (all run after the damping fix, b33f594) ----------
if ! done_ OLD42; then
  while read run path; do
    cp $path $OUT/rollout/$run.jsonl && compare $run > /dev/null
  done <<EOF
v2_100k_s42 round2b_results/rollout/v2_100k.jsonl
v2_160k_s42 round2b_results/rollout/v2_160k.jsonl
v3_100k_s42 round3_results/reroll/20261214-133514.jsonl
v3_160k_s42 round3_results/reroll/20261214-130647.jsonl
v4b_100k_s42 round4_results/100k_rollout.jsonl
v4b_160k_s42 round4_results/160k_rollout.jsonl
v1_60k_s42 round2b_results/rollout/v1_60k.jsonl
v2_60k_s42 round3_results/reroll/20261214-150335.jsonl
EOF
  say "OLD42 DONE"
fi

# ---------- 4. summary and best model ----------
args=""
for m in v3_160k v4b_160k v3_160k_h4 v3_100k v4b_100k v2_100k v2_160k; do
  for s in 42 1 2 3; do args="$args $m:$s=$OUT/rollout/${m}_s$s.jsonl"; done
done
.venv/bin/python $R5/summarize.py --out $OUT/summary $args > $OUT/logs/summarize.log 2>&1
BEST=$(.venv/bin/python -c "import json; print(json.load(open('$OUT/summary/best.json'))['name'])") \
  || { say "SUMMARY FAILED (see $OUT/logs/summarize.log)"; exit 1; }
say "SUMMARY DONE best=$BEST ($(grep '^BEST' $OUT/summary/summary.txt))"

# ---------- 5. screenshots of the best model ----------
if ! done_ SHOTS; then
  extra=""; case $BEST in *_h4) extra="--policy_action_horizon=4" ;; esac
  say "SHOTS start $BEST $(ckpt_of $BEST) $extra"
  ( source scripts/sim_env.sh
    python -u ~/shot_rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
      --policy_checkpoint_path=$(ckpt_of $BEST) $extra \
      --device=cuda --enable_cameras --headless --eval_rounds=12 --num_envs=4 --seed=42 ) > $OUT/logs/shots.log 2>&1
  rc=$?
  log=$(ls -t outputs/shot_rollout/*.jsonl 2>/dev/null | head -1)
  if [ -n "$log" ]; then
    cp -r $log ${log%.jsonl} $OUT/shots/
    say "SHOTS DONE rc=$rc $(grep -c '"status": "succeeded"' $log)/12 succeeded, $(find ${log%.jsonl} -type f | wc -l) files"
  else
    say "SHOTS FAILED rc=$rc (see $OUT/logs/shots.log)"
  fi
fi

# ---------- 6. dataset verify figures ----------
if ! done_ VERIFY; then
  for d in v1 v2 v3; do
    uv run python scripts/store.py verify --store stores/cup_stacking_$d $SPECS --format text > $OUT/verify/$d.log 2>&1
    mkdir -p $OUT/verify/$d && cp stores/cup_stacking_$d/figures/*.png $OUT/verify/$d/ 2>/dev/null
  done
  say "VERIFY DONE"
fi

tar czf ~/round5_out.tgz -C $R5 out
say "ALL DONE ($(du -sh ~/round5_out.tgz | cut -f1) in ~/round5_out.tgz)"
