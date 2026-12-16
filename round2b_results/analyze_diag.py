"""Classifies where each diagnostic rollout episode failed and where the arm stood still.

Trace columns (one row per policy step, 60 Hz): blue xyz, pink xyz, ee xyz, 7 arm joint targets,
gripper command (+1 open, -1 close). Usage: python analyze_diag.py <trace dir>
"""
import glob
import os
import sys

import numpy as np

LIFT = 0.03          # blue cup counts as lifted when 3 cm above its start height
STILL = 0.0003       # ee moves less than 0.3 mm per step (1.8 cm/s) -> standing still
LONG_STILL = 60      # 1 s at 60 Hz

d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "ep*.npy"))):
    a = np.load(f)
    if len(a) < 2:
        continue
    name = os.path.basename(f)[:-4]
    ep, status = int(name[2:5]), name.split("_", 1)[1]
    blue, pink, ee, grip = a[:, 0:3], a[:, 3:6], a[:, 6:9], a[:, 16]
    z0 = blue[0, 2]
    lifted = blue[:, 2] - z0 > LIFT
    dxy = np.linalg.norm(blue[:, :2] - pink[:, :2], axis=1)
    dz = blue[:, 2] - pink[:, 2]
    held_end = lifted[-1] and grip[-1] < 0
    first_lift = int(np.argmax(lifted)) if lifted.any() else None

    if status == "succeeded":
        kind = "success"
    elif not lifted.any():
        kind = "A never lifted (grasp)"
    elif held_end and dxy[-1] > 0.02:
        kind = "B holding, xy off target" + (" (near: 2-6 cm)" if dxy[-1] < 0.06 else " (far: >6 cm)")
    elif held_end:
        kind = "C holding above target, height not in 8-10 cm"
    elif dxy[-1] < 0.06:
        kind = "D released near pink cup, not stacked (xy %.1f cm, dz %.1f cm)" % (dxy[-1] * 100, dz[-1] * 100)
    else:
        kind = "E dropped away from pink cup"

    # Longest stretch of standing still and what was going on then.
    speed = np.r_[0, np.linalg.norm(np.diff(ee, axis=0), axis=1)]
    still = speed < STILL
    best, cur, best_end = 0, 0, 0
    for i, s in enumerate(still):
        cur = cur + 1 if s else 0
        if cur > best:
            best, best_end = cur, i
    mid = best_end - best // 2
    if best < LONG_STILL:
        phase = "-"
    elif not lifted[mid]:
        phase = "before lift (gripper %s)" % ("closed" if grip[mid] < 0 else "open")
    else:
        phase = "holding cup, xy to pink %.1f cm, dz %.1f cm" % (dxy[mid] * 100, dz[mid] * 100)
    still_frac = still[: (first_lift or len(still))].mean()
    rows.append((ep, status, len(a), kind, best / 60, phase, dxy[-1], dz[-1], first_lift))

print(f"{'ep':>3} {'status':9} {'sec':>5}  {'longest still':>13}  kind / still phase")
for ep, status, n, kind, still_s, phase, dxy_e, dz_e, fl in rows:
    if status != "succeeded" or still_s >= 1:
        print(f"{ep:3d} {status:9} {n/60:5.1f}  {still_s:11.1f} s  {kind}  | still: {phase}")

print("\nSummary")
succ = [r for r in rows if r[1] == "succeeded"]
fail = [r for r in rows if r[1] != "succeeded"]
print(f"  episodes {len(rows)}, succeeded {len(succ)}, failed {len(fail)}")
kinds = {}
for r in fail:
    k = r[3].split(" (xy")[0]
    kinds[k] = kinds.get(k, 0) + 1
for k, v in sorted(kinds.items()):
    print(f"  {v:3d}  {k}")
for label, group in (("succeeded", succ), ("failed", fail)):
    if group:
        s = np.array([r[4] for r in group])
        print(f"  longest still stretch, {label}: median {np.median(s):.1f} s, max {s.max():.1f} s, "
              f">=1 s in {int((s >= 1).sum())}/{len(group)}")
if succ:
    print(f"  success time: median {np.median([r[2] for r in succ]) / 60:.1f} s, "
          f"max {max(r[2] for r in succ) / 60:.1f} s (timeout 20 s)")
