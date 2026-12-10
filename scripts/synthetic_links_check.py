"""Step 3b (D46): does the full six-link rule (regression + model + checks) get the planted truth right?

  uv run python scripts/synthetic_links_check.py
Reads outputs/all_links_synthetic_links_verdicts.csv and outputs/all_links_synthetic_null_verdicts.csv
(written by scripts/all_links.py --tag synthetic_links / synthetic_null).
Correct = planted link rated Robust or Supported; absent link rated Weak or None (Weak links are not interpreted
as links in the paper). Also shown: the regression part alone (stats rule) and the model part alone.
"""
import pandas as pd

pd.set_option("display.width", 200)
TRUTH = {"links": {"cognition -> function", "cognition -> behavior"}, "null": set()}
rows = []
for label in ("links", "null"):
    v = pd.read_csv(f"outputs/all_links_synthetic_{label}_verdicts.csv")
    for r in v.itertuples():
        planted = r.link in TRUTH[label]
        rows.append({"dataset": label, "link": r.link, "planted": planted, "regression (stats rule)": r.stats_rule,
                     "model horizons > 2 SD": r.model_horizons, "checks hold": r.checks_hold, "verdict": r.verdict,
                     "correct": (r.verdict in ("Robust", "Supported")) == planted,
                     "regression correct": bool(r.stats_rule) == planted,
                     "model correct": (r.model_horizons >= 2) == planted})
t = pd.DataFrame(rows)
for label in ("links", "null"):
    print(f"\n=== {label} dataset")
    print(t[t.dataset == label].drop(columns="dataset").to_string(index=False))
t.to_csv("outputs/synthetic_links_check.csv", index=False)
print(f"\nFull rule correct: {int(t['correct'].sum())} of 12 | regression alone: {int(t['regression correct'].sum())} of 12 | "
      f"model alone: {int(t['model correct'].sum())} of 12")
print("PASS (D46 rule: all 12 verdicts correct)" if t["correct"].all() else "NOT PASSED (see rows above)")
