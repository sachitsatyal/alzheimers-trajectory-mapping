"""Step 3: does the scramble test recover the planted links, and only those? (D44 rule)

  uv run python scripts/synthetic_check.py --links SYNL --null SYNN
Reads outputs/horizons/<prefix>_s1..s3_val_no_cdr_scramble.csv (from scripts/horizons.py --scramble).
A link is flagged when the mean % CRPS increase over 3 models exceeds 2 SD at >= 2 of 3 horizons
(primary outcome per target: function = IADL, behavior = NPI-Q severity, cognition = MMSE) -- the rule used for the
real ABC map.
"""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--links", default="SYNL")
parser.add_argument("--null", default="SYNN")
parser.add_argument("--variant", default="no_cdr")
args = parser.parse_args()
pd.set_option("display.width", 200)
PRIMARY = {"A": "IADL", "B": "NPIQ_SEV", "C": "MMSE"}
NAMES = {"A": "function", "B": "behavior", "C": "cognition"}
PLANTED = {"links": {("C", "A"): 0.35, ("C", "B"): 0.12}, "null": {}}


def table(prefix):
    files = [Path("outputs/horizons") / f"{prefix}_s{s}_val_{args.variant}_scramble.csv" for s in (1, 2, 3)]
    long = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    per_run = long.groupby(["run", "history", "outcome", "h"])["pct"].mean().reset_index()
    m = per_run.groupby(["history", "outcome", "h"])["pct"].mean().unstack("h")
    s = per_run.groupby(["history", "outcome", "h"])["pct"].std().unstack("h")
    return m, s, long["run"].nunique()


verdicts = []
for label, prefix in [("links", args.links), ("null", args.null)]:
    m, s, n_runs = table(prefix)
    print(f"\n=== {label} dataset ({prefix}, {n_runs} models): % CRPS increase of the primary outcome, h = 1 / 2 / 3")
    for src in "ABC":
        for tgt in "ABC":
            out = PRIMARY[tgt]
            mean, sd = m.loc[(src, out)], s.loc[(src, out)]
            flags = (mean > 2 * sd) & (mean > 0)
            flagged = int(flags.sum()) >= 2
            cells = " / ".join(f"{mean[h]:5.1f}{'*' if flags[h] else ' '}" for h in mean.index)
            if src == tgt:
                print(f"  {NAMES[src]:9s} -> own ({out:8s}) {cells}   (sanity: own history)")
                continue
            planted = PLANTED[label].get((src, tgt), 0.0)
            ok = flagged == (planted > 0)
            verdict = ("recovered" if planted > 0 else "false positive") if flagged else ("MISSED" if planted > 0 else "correctly absent")
            verdicts.append({"dataset": label, "link": f"{NAMES[src]} -> {NAMES[tgt]}", "planted": planted,
                             "h1": mean.iloc[0], "h2": mean.iloc[1], "h3": mean.iloc[2], "flagged": flagged,
                             "verdict": verdict, "correct": ok})
            print(f"  {NAMES[src]:9s} -> {NAMES[tgt]:9s} ({out:8s}) {cells}   planted {planted:.2f}: {verdict}")
v = pd.DataFrame(verdicts)
v.to_csv("outputs/synthetic_check.csv", index=False)
ordering = None
L = v[v.dataset == "links"].set_index("link")
if {"cognition -> function", "cognition -> behavior"} <= set(L.index):
    ordering = L.loc["cognition -> function", ["h1", "h2", "h3"]].mean() > L.loc["cognition -> behavior", ["h1", "h2", "h3"]].mean()
print(f"\nCorrect decisions: {int(v['correct'].sum())} of {len(v)} "
      f"({int(v[v.dataset == 'links']['correct'].sum())}/6 with links, {int(v[v.dataset == 'null']['correct'].sum())}/6 null)")
print(f"Strong link larger than weak link: {ordering}")
print("PASS (D44 rule)" if v["correct"].all() and ordering else "NOT PASSED (see rows above)")
print("Saved outputs/synthetic_check.csv")
