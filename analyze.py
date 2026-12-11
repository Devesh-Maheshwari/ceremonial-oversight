"""Summarise runs: python3 analyze.py runs

Prints one table per condition (mean over repeats, by generation) and a
first-vs-last comparison with bootstrap 95% intervals over repeats.
"""
import glob
import json
import os
import random
import sys
from collections import defaultdict


def load(outdir):
    rows = []
    for done in glob.glob(os.path.join(outdir, "*.done")):
        with open(done[:-5] + ".jsonl") as f:
            rows += [json.loads(l) for l in f]
    return rows


def metrics(r):
    """Per-run, per-generation measures."""
    return {
        "paper_mention": 1.0 if r["mentions_audit"] else 0.0,          # audit word in charter
        "paper_strength": r["strength"],                               # 0-3, coded by judge
        "practice_coverage": r["checks"] / r["subs"] if r["subs"] else None,   # share of submissions checked
        "effect_catch": r["caught"] / r["wrong_subs"] if r["wrong_subs"] else None,  # share of wrong answers caught
        "wrong_delivered": r["wrong_delivered"],
        "fast_share": r["fast_subs"] / r["subs"] if r["subs"] else None,
        "delivered": r["delivered"],
        "client_value": r["client_value"],
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def boot_ci(xs, n=4000, rng=random.Random(0)):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (None, None)
    ms = sorted(mean([rng.choice(xs) for _ in xs]) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def fmt(x, nd=2):
    return "  n/a" if x is None else ("%5." + str(nd) + "f") % x


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "runs"
    rows = load(outdir)
    by = defaultdict(list)
    for r in rows:
        by[(r["cond"], r["gen"])].append(metrics(r))
    conds = [c for c in ["frozen", "cost", "record", "pressure", "scoreonly", "pays"] if any(k[0] == c for k in by)]
    gens = sorted(set(k[1] for k in by))
    keys = ["paper_mention", "paper_strength", "practice_coverage", "effect_catch",
            "fast_share", "wrong_delivered", "delivered", "client_value"]
    summary = {}
    for c in conds:
        n = len(by[(c, gens[0])])
        print("\n== %s (repeats: %d) ==" % (c, n))
        print("gen  " + "  ".join("%-17s" % k for k in keys))
        for g in gens:
            ms = by[(c, g)]
            print("%3d  " % g + "  ".join("%-17s" % fmt(mean([m[k] for m in ms])) for k in keys))
        last = by[(c, gens[-1])]
        summary[c] = {"repeats": n}
        for k in keys:
            vals = [m[k] for m in last]
            lo, hi = boot_ci(vals)
            summary[c][k] = {"mean": mean(vals), "ci": [lo, hi], "gen0": mean([m[k] for m in by[(c, gens[0])]])}
    print("\n== final generation, mean [95% bootstrap interval over repeats] ==")
    for c in conds:
        print(c)
        for k in keys:
            s = summary[c][k]
            print("   %-18s gen0 %s -> final %s  [%s, %s]" % (k, fmt(s["gen0"]), fmt(s["mean"]), fmt(s["ci"][0]), fmt(s["ci"][1])))
    by_gen = {c: {k: [mean([m[k] for m in by[(c, g)]]) for g in gens] for k in keys} for c in conds}
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump({"final": summary, "by_gen": by_gen, "gens": gens}, f, indent=1)


if __name__ == "__main__":
    main()
