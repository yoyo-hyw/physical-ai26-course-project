"""Round 5 summary: success per model and seed, pooled rate with a 95% Wilson interval, paired
comparisons on identical episodes, the data x steps grid, and the best model.

Usage:
  python summarize.py --out DIR  NAME:SEED=path/to/rollout.jsonl  [NAME:SEED=...]  ...

NAME is e.g. v3_160k, v4b_100k or v3_160k_h4 (h4 = run with --policy_action_horizon=4).
Writes DIR/summary.txt, DIR/summary.json and DIR/best.json. Standard library only.
"""
import argparse
import json
import math
import os
import re
from collections import defaultdict

# Tie-break order for the best model: on equal pooled success the earlier name wins. v3 160k first
# because it is the simplest recipe and its loss curve is on W&B (V4B was trained without W&B).
PRIORITY = ["v3_160k", "v4b_160k", "v3_160k_h4", "v3_100k", "v4b_100k", "v2_100k", "v2_160k"]
GRID_DATA = ["v2", "v3", "v4b"]
GRID_STEPS = ["100k", "160k"]
DATA_LABEL = {"v2": "v2 (105 ep)", "v3": "v3 (282 ep)", "v4b": "V4B (v3 data, resampled)"}


def load(path):
    header, eps = None, {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("type") == "header":
                header = d
            elif d.get("type") == "episode":
                eps[d["episode"]] = d
    return header, eps


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def binom_two_sided(b, c):
    """Exact McNemar test on b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def factor_key(ep):
    return json.dumps(ep["factors"], sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    runs = {}  # (name, seed) -> dict
    for spec in args.runs:
        m = re.fullmatch(r"([^:]+):(\d+)=(.+)", spec)
        if not m:
            raise SystemExit(f"bad run spec {spec!r}")
        name, seed, path = m.group(1), int(m.group(2)), m.group(3)
        if not os.path.isfile(path):
            print(f"skip (missing): {spec}")
            continue
        h, eps = load(path)
        if h.get("seed") != seed:
            raise SystemExit(f"{spec}: header seed {h.get('seed')} != {seed}")
        runs[(name, seed)] = {"path": path, "header": h, "eps": eps,
                              "succ": sum(e["status"] == "succeeded" for e in eps.values()), "n": len(eps)}

    out = []
    p = out.append
    names = sorted({n for n, _ in runs}, key=lambda n: (PRIORITY.index(n) if n in PRIORITY else 99, n))
    seeds = sorted({s for _, s in runs})

    # Sanity: one eval file, and identical start factors for every model under the same seed.
    shas = {r["header"].get("eval_sha256") for r in runs.values()}
    p(f"eval_sha256 values: {sorted(s or '?' for s in shas)}" + ("" if len(shas) == 1 else "   <-- MORE THAN ONE"))
    factors_ok = True
    for s in seeds:
        group = [(n, runs[(n, s)]) for n in names if (n, s) in runs]
        ref_name, ref = group[0]
        for n, r in group[1:]:
            same = r["eps"].keys() == ref["eps"].keys() and all(
                factor_key(r["eps"][i]) == factor_key(ref["eps"][i]) for i in ref["eps"])
            if not same:
                factors_ok = False
                p(f"WARNING seed {s}: start factors of {n} differ from {ref_name}")
    p(f"start factors identical across models for each seed: {factors_ok}")
    p("")

    # Per model and seed.
    width = max(len(n) for n in names) + 2
    p("Successes per seed (out of n episodes) and pooled")
    p("model".ljust(width) + "".join(f"seed {s}".rjust(10) for s in seeds)
      + "     pooled     rate   95% CI           mean+-sd over seeds")
    summary = {}
    for n in names:
        row, ks, ns, rates = [], 0, 0, []
        for s in seeds:
            r = runs.get((n, s))
            if r is None:
                row.append("-".rjust(10))
                continue
            row.append(f"{r['succ']}/{r['n']}".rjust(10))
            ks += r["succ"]; ns += r["n"]; rates.append(r["succ"] / r["n"])
        lo, hi = wilson(ks, ns)
        mean = sum(rates) / len(rates)
        sd = math.sqrt(sum((x - mean) ** 2 for x in rates) / (len(rates) - 1)) if len(rates) > 1 else 0.0
        p(n.ljust(width) + "".join(row)
          + f"   {ks:>3}/{ns:<4}  {ks / ns:6.1%}   [{lo:5.1%}, {hi:5.1%}]   {mean:5.1%} +- {sd:4.1%}")
        summary[n] = {"successes": ks, "episodes": ns, "rate": ks / ns, "ci95": [lo, hi],
                      "seeds": {str(s): [runs[(n, s)]["succ"], runs[(n, s)]["n"]] for s in seeds if (n, s) in runs},
                      "seed_mean": mean, "seed_sd": sd}
    p("")

    # Data x steps grid.
    p("Data x training steps (pooled over seeds)")
    p("data".ljust(28) + "".join(st.rjust(22) for st in GRID_STEPS) + "      100k -> 160k")
    for d in GRID_DATA:
        cells, rates = [], []
        for st in GRID_STEPS:
            v = summary.get(f"{d}_{st}")
            if v is None:
                cells.append("-".rjust(22)); rates.append(None)
            else:
                cells.append(f"{v['successes']}/{v['episodes']} {v['rate']:.1%}".rjust(22)); rates.append(v["rate"])
        delta = f"{(rates[1] - rates[0]) * 100:+.1f} pt" if None not in rates else ""
        p(DATA_LABEL[d].ljust(28) + "".join(cells) + "      " + delta)
    p("")

    # Paired comparisons: same seed means the same start factors, so compare episode by episode.
    pairs = [("v3_160k", "v2_160k"), ("v3_100k", "v2_100k"), ("v3_160k", "v3_100k"), ("v2_160k", "v2_100k"),
             ("v4b_160k", "v3_160k"), ("v4b_100k", "v3_100k"), ("v4b_160k", "v4b_100k"), ("v3_160k_h4", "v3_160k")]
    p("Paired comparisons over the seeds both models ran (A vs B)")
    p("  A only = episodes A solved and B did not; exact McNemar p on those discordant episodes")
    p("  'seeds A ahead' = in how many seeds A had more successes than B")
    for a, b in pairs:
        common = [s for s in seeds if (a, s) in runs and (b, s) in runs]
        if not common:
            continue
        ka = kb = only_a = only_b = ahead = 0
        for s in common:
            ea, eb = runs[(a, s)]["eps"], runs[(b, s)]["eps"]
            for i in ea:
                sa, sb = ea[i]["status"] == "succeeded", eb[i]["status"] == "succeeded"
                ka += sa; kb += sb; only_a += sa and not sb; only_b += sb and not sa
            ahead += runs[(a, s)]["succ"] > runs[(b, s)]["succ"]
        pv = binom_two_sided(only_a, only_b)
        p(f"  {a:>11} vs {b:<9} seeds {len(common)}: {ka} vs {kb} successes, A only {only_a}, B only {only_b}, "
          f"p = {pv:.3f}, seeds A ahead {ahead}/{len(common)}")
    p("")

    # Best model: most pooled successes among models with every seed, ties broken by PRIORITY.
    full = [n for n in names if all((n, s) in runs for s in seeds)]
    best = max(full, key=lambda n: (summary[n]["successes"], -(PRIORITY.index(n) if n in PRIORITY else 99)))
    ref = runs[(best, seeds[0])]["header"]
    best_info = {"name": best, "checkpoint": ref.get("checkpoint"),
                 "horizon": 4 if best.endswith("_h4") else None, **summary[best]}
    p(f"BEST: {best}  {summary[best]['successes']}/{summary[best]['episodes']} "
      f"({summary[best]['rate']:.1%}), checkpoint {best_info['checkpoint']}, horizon {best_info['horizon'] or 'checkpoint default'}")
    close = [n for n in full if n != best and summary[n]["ci95"][1] >= summary[best]["ci95"][0]]
    if close:
        p(f"  95% intervals overlap with: {', '.join(close)} (not a significant difference)")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"models": summary, "runs": {f"{n}:{s}": r["path"] for (n, s), r in runs.items()}}, f, indent=1)
    with open(os.path.join(args.out, "best.json"), "w") as f:
        json.dump(best_info, f, indent=1)


if __name__ == "__main__":
    main()
