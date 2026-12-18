"""Contact sheets from the round 5 rollout screenshots (frames saved by make_shot_rollout.py).

Usage: python make_sheets.py <shots run folder> <output folder> [episode folder names ...]

For each episode named: one sheet with 12 evenly spaced front frames (top 3 rows) and the matching
wrist frames (bottom 3 rows), each labelled with its time in seconds (60 Hz control). Also writes
final_frames.jpg: the last saved front frame of every episode, labelled with episode and status.
"""
import os
import sys

from PIL import Image, ImageDraw

HZ = 60
CELL = (320, 240)
COLS = 4


def frames(folder, cam):
    names = sorted(f for f in os.listdir(folder) if f.startswith(cam + "_") and f.endswith(".jpg"))
    return [(int(n[len(cam) + 1:-4]), os.path.join(folder, n)) for n in names]


def label(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 * len(text) + 8, 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 255))
    return img


def tile(items, cols):
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (CELL[0] * cols, CELL[1] * rows), "white")
    for i, (text, path) in enumerate(items):
        img = Image.open(path).convert("RGB").resize(CELL)
        sheet.paste(label(img, text), ((i % cols) * CELL[0], (i // cols) * CELL[1]))
    return sheet


def pick(seq, n):
    if len(seq) <= n:
        return seq
    return [seq[round(i * (len(seq) - 1) / (n - 1))] for i in range(n)]


def main():
    run, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    episodes = sorted(d for d in os.listdir(run) if os.path.isdir(os.path.join(run, d)))
    for ep in sys.argv[3:]:
        folder = os.path.join(run, ep)
        front = pick(frames(folder, "front"), 12)
        wrist = dict(frames(folder, "wrist"))
        items = [(f"front t={s / HZ:.1f}s", p) for s, p in front]
        items += [(f"wrist t={s / HZ:.1f}s", wrist[s]) for s, _ in front if s in wrist]
        tile(items, COLS).save(os.path.join(out, f"{ep}.jpg"), quality=85)
        print("wrote", ep)
    last = [(f"{ep} t={frames(os.path.join(run, ep), 'front')[-1][0] / HZ:.1f}s",
             frames(os.path.join(run, ep), "front")[-1][1]) for ep in episodes]
    tile(last, COLS).save(os.path.join(out, "final_frames.jpg"), quality=85)
    print("wrote final_frames.jpg")


if __name__ == "__main__":
    main()
