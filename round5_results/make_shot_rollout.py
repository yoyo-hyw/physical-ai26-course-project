"""Builds ~/shot_rollout.py: a copy of scripts/rollout.py that also saves the policy's camera images
(the same front and wrist images the policy sees) every SHOT_EVERY steps for every env, as JPEGs.
The repo's rollout.py and eval/ are not modified, and saving reads observations only, so the policy
and the success check behave exactly as in rollout.py.

Frames go to outputs/shot_rollout/<run>/epNNN_<status>/<camera>_<step>.jpg; the last saved frame of an
episode is within SHOT_EVERY steps of its end. The jsonl goes to outputs/shot_rollout/ so it cannot be
mistaken for a normal rollout log.

Usage: python make_shot_rollout.py <repo>/scripts/rollout.py ~/shot_rollout.py
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
code = open(src, encoding="utf-8").read()


def replace_once(old, new):
    global code
    assert code.count(old) == 1, f"expected exactly one match for: {old[:60]!r}"
    code = code.replace(old, new)


# 1. jsonl and frames into their own folder.
replace_once(
    'path = os.path.join("outputs", "rollout", f"{time.strftime(\'%Y%m%d-%H%M%S\')}.jsonl")',
    'path = os.path.join("outputs", "shot_rollout", f"{time.strftime(\'%Y%m%d-%H%M%S\')}.jsonl")\n'
    '    os.makedirs(os.path.dirname(path), exist_ok=True)\n'
    '    globals()["_SHOT_DIR"] = path[:-len(".jsonl")]\n'
    '    os.makedirs(_SHOT_DIR, exist_ok=True)',
)

# 2. Keep frames after each step, skipping envs that are done or were just auto-reset.
replace_once(
    "                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)\n",
    "                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)\n"
    "                _shot_record(obs_dict, done_mask, reset_terminated | reset_time_outs, batch)\n",
)

# 3. Write one folder per episode when the round's episodes are logged.
replace_once(
    "            rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction)\n",
    "            rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction)\n"
    "            _shot_dump(episodes_done + e, e, status)\n",
)
replace_once(
    "        rollout_log.flush()\n",
    "        rollout_log.flush()\n"
    "        _SHOT_BUF.clear()\n"
    "        _SHOT_STEP[0] = 0\n",
)

helpers = '''

# ---- camera frames (added by make_shot_rollout.py) ----
import numpy as _np

SHOT_EVERY = 10  # steps; 60 Hz control, so 6 frames per second
_SHOT_BUF = {}
_SHOT_STEP = [0]


def _shot_cameras(policy_obs):
    return [k for k, v in policy_obs.items()
            if isinstance(v, torch.Tensor) and v.ndim == 4 and v.shape[-1] == 3]


def _shot_record(obs_dict, done_mask, now_done, batch):
    _SHOT_STEP[0] += 1
    if _SHOT_STEP[0] % SHOT_EVERY:
        return
    policy_obs = obs_dict["policy"]
    skip = (done_mask | now_done).cpu().numpy()
    for cam in _shot_cameras(policy_obs):
        img = policy_obs[cam]
        if img.dtype != torch.uint8:
            img = (img.float().clamp(0, 1) * 255).to(torch.uint8) if img.max() <= 1.0 else img.clamp(0, 255).to(torch.uint8)
        img = img.cpu().numpy()
        for e in range(batch):
            if not skip[e]:
                _SHOT_BUF.setdefault(e, []).append((cam, _SHOT_STEP[0], img[e]))


def _shot_dump(episode, e, status):
    folder = os.path.join(_SHOT_DIR, f"ep{episode:03d}_{status}")
    os.makedirs(folder, exist_ok=True)
    frames = _SHOT_BUF.get(e, [])
    try:
        from PIL import Image
    except ImportError:  # no Pillow in this environment: keep raw frames, convert to JPEG elsewhere
        _np.savez_compressed(os.path.join(folder, "frames.npz"),
                             **{f"{cam}_{step:04d}": img for cam, step, img in frames})
        return
    for cam, step, img in frames:
        Image.fromarray(img).save(os.path.join(folder, f"{cam}_{step:04d}.jpg"), quality=90)
# ---- end camera frames ----

'''

marker = "\ndef main("
assert code.count(marker) == 1, "could not find def main("
code = code.replace(marker, helpers + marker)

open(dst, "w", encoding="utf-8").write(code)
print("wrote", dst)
