# Round 5: multi-seed evaluation, action horizon, rollout screenshots and coverage figures

No training in this round. Every checkpoint from rounds 2–4 that matters for the report was rolled out
on three more seeds, so each model is judged on 200 episodes instead of 50. We also tested a shorter
action horizon and saved camera frames and coverage figures for the report.

- **Machine**: one RTX 4090 started from `physical-ai-group3-snapshot-1`. Code at `1b45b2c`, which
  includes the upstream joint damping fix `b33f594`. The run took 2026-12-18 03:06 → 20:05 UTC,
  about 15.3 h of machine time including setup and collection, ≈ 7.5 credits.
- **Driver**: `run_round5.sh`. Progress log: `round5_status.txt`.

## Evaluation protocol

| Item | Value |
|---|---|
| Eval file | `eval/cup_stacking_eval.py`, sha256 `5e9afa82…6b83cf`, the same in every log |
| Episodes | 50 per seed, `--num_envs=4`, 20 s per episode |
| Seeds | 42 (from earlier rounds), 1, 2, 3 (this round) |
| Success | the eval's criterion: blue cup within 2 cm of the pink cup in xy and 8–10 cm above it; no release required |
| Pairing | for a given seed, every model sees identical start positions and lighting (checked by `summarize.py`) |
| Statistics | pooled rate with a 95% Wilson interval; paired exact McNemar test on the episodes where two models disagree |

The seed 42 runs come from earlier rounds and were all made after the damping fix:

| Run | Source file |
|---|---|
| v2 100k and v2 160k | `round2b_results/rollout/` |
| v3 100k | `round3_results/reroll/20261214-133514.jsonl` |
| v3 160k | `round3_results/reroll/20261214-130647.jsonl` |
| V4B | `round4_results/{100k,160k}_rollout.jsonl` |

Copies of all of them are in `rollout/*_s42.jsonl`.

## Models

All six checkpoints are pinned to Hugging Face revisions, downloaded without `training_state`:

| Name | Repository | Revision |
|---|---|---|
| v2 100k | `YoyoWu/diffusion_cup_v2_160k` (branch `step-100000`) | `7af03c66cb8f756bf86bc074d14ea1330948371c` |
| v2 160k | `YoyoWu/diffusion_cup_v2_160k` | `17854e6d7167554d8eefe61ca362e5db0a9e367f` |
| v3 100k | `YoyoWu/diffusion_cup_v3` (the 100k push, `steps: 100000` in train_config) | `8afb40da2e9669e5bf8867b06bc1ac314790529c` |
| v3 160k | `YoyoWu/diffusion_cup_v3` | `55d3bbe3060c73cac71b33e1afe8dc8d4c02d5ef` |
| V4B 160k / 100k | `YoyoWu/diffusion_cup_v4b` (root / `checkpoint-100000/`) | `d007fbf36549fa87e1db0b4eee75df5dfd37ba60` |

The training data behind them:

- v2: 105 demonstrations.
- v3: 282 demonstrations.
- V4B: the v3 data with motion-aware resampling.

## Results (experiment A)

| Model | seed 42 | seed 1 | seed 2 | seed 3 | Pooled | 95% CI |
|---|---|---|---|---|---|---|
| **v3 160k** | 41 | 44 | 43 | 44 | **172/200 (86.0%)** | 80.5–90.1% |
| V4B 160k | 41 | 41 | 41 | 38 | 161/200 (80.5%) | 74.5–85.4% |
| V4B 100k | 37 | 40 | 38 | 37 | 152/200 (76.0%) | 69.6–81.4% |
| v3 100k | 36 | 35 | 38 | 40 | 149/200 (74.5%) | 68.0–80.0% |
| v2 100k | 35 | 39 | 31 | 31 | 136/200 (68.0%) | 61.2–74.1% |
| v2 160k | 28 | 37 | 30 | 30 | 125/200 (62.5%) | 55.6–68.9% |

### Data × training steps

| Data | 100k | 160k | 100k → 160k |
|---|---|---|---|
| v2 (105 demos) | 68.0% | 62.5% | −5.5 pt; lower in 4/4 seeds, p = 0.16 |
| v3 (282 demos) | 74.5% | 86.0% | +11.5 pt; higher in 4/4 seeds, **p = 0.003** |
| V4B (v3 data, resampled) | 76.0% | 80.5% | +4.5 pt; higher in 4/4 seeds, p = 0.29 |

### Paired comparisons (4 seeds)

| Comparison | Successes | p | Notes |
|---|---|---|---|
| v3 160k vs v2 160k | 172 vs 125 | **< 0.001** | v3 better in 4/4 seeds |
| v3 100k vs v2 100k | 149 vs 136 | 0.21 | v3 better in 3/4 seeds |
| V4B 160k vs v3 160k | 161 vs 172 | 0.16 | V4B never ahead |
| V4B 100k vs v3 100k | 152 vs 149 | 0.80 | |

### Reading

- **More data pays off only with longer training.** At 100k the v2 and v3 data give similar success.
  At 160k v3 is clearly better, because v3 keeps improving with more steps while v2 does not.
- **The v2 decline from 100k to 160k is smaller than seed 42 alone suggested.** Seed 42 showed
  −14 pt; over 4 seeds it is −5.5 pt and not significant. A single 50-episode seed was misleading
  here.
- **The round 4 resampling (V4B) does not beat plain v3.**
- **Success varies by seed.** The seed-to-seed standard deviation is 2.8–7.9 pt per model, so a
  50-episode result is uncertain by several episodes.

## Action horizon (experiment B)

v3 160k with `--policy_action_horizon=4`, compared with the checkpoint default of 8:

| | seed 42 | seed 1 | seed 2 | seed 3 | Pooled |
|---|---|---|---|---|---|
| horizon 4 | 41 | 43 | 40 | 38 | 162/200 (81.0%) |
| horizon 8 (default) | 41 | 44 | 43 | 44 | 172/200 (86.0%) |

Horizon 4 is never ahead in any seed (p = 0.21), and its rollouts took about 2.5× longer because of
twice as many policy calls. **The checkpoint default stays.**

## Best model

**v3 160k** (`YoyoWu/diffusion_cup_v3` @ `55d3bbe`), with the checkpoint's own settings
(`n_action_steps` 8): 172/200 = 86.0%.

- Its 95% interval overlaps those of V4B 160k, v3 160k at horizon 4 and V4B 100k, so it is the best
  estimate, not a significant winner over those three.
- Its loss curve is on W&B: run `wmdkzm2a` (yoyo6666-personal/lerobot), which covers 0–160k because the resume wrote to the same run.

## Coverage: success in and out of the dataset's coverage (summed over seeds)

| Model | Inside coverage | Outside coverage |
|---|---|---|
| v2 100k | 129/169 (76%) | 7/31 (23%) |
| v2 160k | 120/169 (71%) | 5/31 (16%) |
| v3 / V4B (all) | every rollout episode is inside the v3 coverage | — |
| v2 60k (seed 42, for reference) | 31/43 | 2/7 |
| v1 60k (seed 42, for reference) | 0/2 | 0/48 |

The v2 data does not cover one blue-cup cell (corner at x≈8.83, y≈6.55). Episodes that start there
mostly fail. The v3 data covers every cell the eval samples.

## Screenshots

The best model (v3 160k) was run on seed 42, episodes 0–11, saving the front and wrist camera images
every 10 steps (6 fps). 10 of the 12 episodes succeeded.

| File | Content |
|---|---|
| `shot_sheets/final_frames.jpg` | the last frame of all 12 episodes |
| `shot_sheets/ep000_succeeded.jpg` | a successful stack, 12 time points, front and wrist |
| `shot_sheets/ep008_failed.jpg` | blue cup grasped and carried, but knocked sideways against the pink cup at ≈12.7 s and never placed |
| `shot_sheets/ep011_failed.jpg` | blue cup knocked over on the table, never lifted |

Episodes 8 and 11 also failed in both earlier seed 42 runs of this model.

The full 1808 frames are not in git. To rebuild them, re-run `make_shot_rollout.py` and the SHOTS
stage of `run_round5.sh`, then run `make_sheets.py`.

## Files

| Path | Content |
|---|---|
| `run_round5.sh` | the whole round: setup, 22 rollouts, summary, screenshots, compare and verify figures |
| `summarize.py` | per-seed and pooled success, Wilson CI, paired McNemar tests, best model |
| `make_shot_rollout.py` | builds `~/shot_rollout.py` from `scripts/rollout.py`. It only reads observations to save frames; `scripts/rollout.py` and `eval/` are not modified |
| `make_sheets.py` | contact sheets from the saved frames |
| `round5_status.txt` | time-stamped progress. The first `SETUP FAILED` line is a wrong expected episode count for v1 (50 instead of 70) in the script, fixed and re-run at once |
| `summary/` | `summary.txt` (all tables above), `summary.json`, `best.json` |
| `rollout/` | all 30 rollout logs used (`<model>_s<seed>.jsonl`) |
| `compare/` | text reports of `store.py compare` |
| `compare_figs/` | coverage heatmaps with the rollout episodes, one folder per rollout |
| `verify/` | `store.py verify` reports and dataset coverage heatmaps for v1, v2 and v3 |
| `logs/` | rollout, download, ingest and summary logs |
| `shots/20261218-195746.jsonl` | rollout log of the screenshot run |
| `shot_sheets/` | contact sheets |

## Reproduce

On a machine from the snapshot, with this repository at `1b45b2c` or later:

```bash
mkdir -p ~/round5
cp round5_results/{run_round5.sh,summarize.py,make_shot_rollout.py} ~/round5/
tmux new -s r5 'bash ~/round5/run_round5.sh'
```
