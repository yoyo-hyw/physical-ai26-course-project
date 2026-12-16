# Round 2b: v2 data retrained with the round-3 recipe

Fork commit at run time: `d12d991` (includes the upstream joint-damping fix, PR #4 / `969c40f`).
GPU: RTX 6000 Ada. All rollouts: `eval/cup_stacking_eval.py`, `--seed=42`, 50 episodes, `--num_envs=4`.

## Purpose

Round 2 trained Diffusion on the v2 dataset (105 episodes) for 60k steps; round 3 trained on v3 (282 episodes)
for 100k then resumed to 160k. To separate the effect of data from the effect of training length, v2 was retrained
with exactly the round-3 recipe (same flags, 100k from scratch, then `--resume=true --steps=160000`).

## Results (post damping fix)

| Model | Data | Steps | Success | In-distribution success |
|---|---|---|---|---|
| v1 60k | v1 | 60k | 0/50 | — |
| v2 60k (round 2) | v2 | 60k | 33/50 | — |
| **v2 100k** | v2 | 100k | **35/50** | 33/43 |
| v2 160k | v2 | 100k → 160k | 28/50 | 27/43 |
| v3 100k (round 3) | v3 | 100k | 36/50 | — |
| v3 160k (round 3) | v3 | 100k → 160k | 41/50 | — |

The v2 60k and v3 rows are the post-fix re-rollouts in `round3_results/`; the rest are from this folder.
For v2 the extra 60k steps lowered success (35 → 28). v2 passes over its data about 20 times by 160k
steps versus about 6 for v3, so overfitting on the smaller dataset is a likely cause (not verified).

Coverage (`compare/`): the blue cup cell x=[8.800, 8.867] y=[6.513, 6.580] has no v2 training episode;
7 of 50 rollouts start there, with 1/7 (160k) and 2/7 (100k) successes.

## Diagnostic: v3 160k failure analysis (`diag_v3_160k/`)

Re-ran v3 160k with per-step traces (blue/pink cup position, end-effector target, actions) to test whether
failures are caused by the policy stalling on static frames. Result reproduced the round-3 score exactly (41/50).

| Failure kind | Count |
|---|---|
| E: dropped the cup away from the pink cup | 5 |
| A: never lifted the cup | 3 |
| B: holding, xy off target | 1 |

- No episode stalled: the longest still stretch was 3.5 s (timeout is 20 s).
- Still time does not separate outcomes: median 0.6 s in successes vs 1.3 s in failures; ≥1 s in 11/41 successes and 5/9 failures.
- The eval counts success once the blue cup sits on the pink cup, before the gripper opens, so release-phase frames are never reached in eval.

## Artifacts

- Models: `YoyoWu/diffusion_cup_v2_160k` — main (160k) `17854e6d7167554d8eefe61ca362e5db0a9e367f`, branch `step-100000` `7af03c66cb8f756bf86bc074d14ea1330948371c`
- Dataset: `YoyoWu/cup_stacking_v2` @ `2d94c7c9293d1845c7caae49c8864384df46b659`
- W&B: https://wandb.ai/yoyo6666-personal/lerobot/runs/gi89kcds

## Files

- `run_v2_160k.sh` — full pipeline (train 100k, upload, resume to 160k, rollouts, compare)
- `make_diag_rollout.py`, `diag_v3.sh`, `analyze_diag.py` — diagnostic rollout and its analysis
- `logs/`, `rollout/`, `compare/`, `round2b_status.txt` — raw outputs (progress bars removed from logs)
- `diag_v3_160k/` — diagnostic jsonl, per-episode traces (`.npy`, 17 columns: blue xyz, pink xyz, ee xyz, 7 joint targets, gripper) and `analysis.txt`
