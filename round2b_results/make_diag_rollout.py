"""Builds ~/diag_rollout.py: a copy of scripts/rollout.py that also records, every policy step and for
every env, the blue cup, pink cup and end-effector positions plus the action. The repo's rollout.py
and eval/ are not modified. Per-episode traces go to outputs/diag_rollout/<run>/epNNN_<status>.npy
(columns: blue xyz, pink xyz, ee xyz, action...), and the jsonl goes to outputs/diag_rollout/ so it
cannot be mistaken for a normal rollout log.

Usage: python make_diag_rollout.py <repo>/scripts/rollout.py ~/diag_rollout.py
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
code = open(src).read()


def replace_once(old, new):
    global code
    assert code.count(old) == 1, f"expected exactly one match for: {old[:60]!r}"
    code = code.replace(old, new)


# 1. jsonl into its own folder.
replace_once(
    'path = os.path.join("outputs", "rollout", f"{time.strftime(\'%Y%m%d-%H%M%S\')}.jsonl")',
    'path = os.path.join("outputs", "diag_rollout", f"{time.strftime(\'%Y%m%d-%H%M%S\')}.jsonl")\n'
    '    os.makedirs(os.path.dirname(path), exist_ok=True)\n'
    '    globals()["_DIAG_DIR"] = path[:-len(".jsonl")]\n'
    '    os.makedirs(_DIAG_DIR, exist_ok=True)',
)

# 2. Record state after each step, skipping envs that are done or were just auto-reset.
replace_once(
    "                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)\n",
    "                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)\n"
    "                _diag_record(env, actions, done_mask, reset_terminated | reset_time_outs, batch)\n",
)

# 3. Dump one trace per episode when the round's episodes are written.
replace_once(
    "            rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction)\n",
    "            rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction)\n"
    "            _diag_dump(episodes_done + e, e, status)\n",
)
replace_once(
    "        rollout_log.flush()\n",
    "        rollout_log.flush()\n"
    "        _DIAG_BUF.clear()\n",
)

helpers = '''

# ---- diagnostics (added by make_diag_rollout.py) ----
import numpy as _np

_DIAG_BUF = {}


def _diag_record(env, actions, done_mask, now_done, batch):
    sc = env.scene
    blue = sc["blue_cup"].data.root_pos_w
    pink = sc["pink_cup"].data.root_pos_w
    ee = sc["ee_frame"].data.target_pos_w[:, 0, :]
    row = torch.cat([blue, pink, ee, actions.to(blue.device).float()], dim=1).cpu().numpy()
    skip = (done_mask | now_done).cpu().numpy()
    for e in range(batch):
        if not skip[e]:
            _DIAG_BUF.setdefault(e, []).append(row[e])


def _diag_dump(episode, e, status):
    trace = _np.array(_DIAG_BUF.get(e, []), dtype=_np.float32)
    _np.save(os.path.join(_DIAG_DIR, f"ep{episode:03d}_{status}.npy"), trace)
# ---- end diagnostics ----

'''

# Insert the helpers right before the main loop's function definition that uses them.
marker = "\ndef main("
assert code.count(marker) == 1, "could not find def main("
code = code.replace(marker, helpers + marker)

open(dst, "w").write(code)
print("wrote", dst)
