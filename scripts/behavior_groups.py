"""Cognition -> behavior with NPI-Q symptom groups (pre-specified in PROJECT_LOG D27).

  uv run python scripts/behavior_groups.py                 # train split
  uv run python scripts/behavior_groups.py --split val     # replication on held-out patients

Reads the 12 NPI-Q items from the raw TARCC file (cached in data/processed/npi_items.csv),
groups them into the EADC-NPI factors (psychosis, hyperactivity, affective, apathy) and runs:
  1 levels          symptoms now ~ worse cognition now (+ age; adjusted: + function)
  2 change          change to the next visit (lag 1), with history covariates (primary),
                    and to 2 and 3 visits later (lag 2, lag 3)
  3 onset           absent -> present at the next visit (odds ratio per 1 SD worse)
  4 slopes          patient behavior slope ~ patient MMSE decline slope (>= 3 visits)
  5 between-person  total NPI-Q, from outputs/cross_lagged_<split>.csv (if present)
Coefficients: per 1 SD worse cognition (levels/change: symptom points; slopes: points/yr
per 1 SD faster MMSE decline). * p<0.05 ** p<0.01 *** p<0.001; † = passes Bonferroni for
4 symptom groups (p < 0.0125). ALL12 = total NPI-Q severity (for comparison).
Saved: outputs/behavior_groups_<split>.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from alzheimers_trajectory_mapping.behavior_groups import (GROUPS, align, alignment_check, add_groups, change_model,
                                                           level_association, onset_model, patient_slopes,
                                                           slope_model, visit_table)
from alzheimers_trajectory_mapping.cross_lagged import HISTORY_COVARIATES, add_composites, visit_pairs
from alzheimers_trajectory_mapping.outcomes import NPI_INFORMANT, NPI_SYMPTOMS

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="train")
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--raw", default="data/raw/TARCC_Main_Data.xlsx")
args = parser.parse_args()
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)

processed = Path(yaml.safe_load(open(args.config))["data"]["processed_dir"])
meta = json.loads((processed / "meta.json").read_text())
arrays = dict(np.load(processed / f"{args.split}.npz", allow_pickle=True))
cons_path = Path(f"outputs/consensus_{args.split}.csv")
dx_of = None
if cons_path.exists():
    cons = pd.read_csv(cons_path)
    dx_of = dict(zip(cons["PATID"], cons["baseline_dx"]))
else:
    print(f"note: {cons_path} not found -> no diagnosis covariate\n")

# 1) NPI-Q items from the raw file (cached; data/ is git-ignored)
cache = processed / "npi_items.csv"
if cache.exists():
    table = pd.read_csv(cache)
else:
    needed = {"PATID", "VISIT", NPI_INFORMANT} | {f"B5_{s}" for s in NPI_SYMPTOMS} | {f"B5_{s}SEV" for s in NPI_SYMPTOMS}
    print(f"reading {args.raw} (NPI-Q columns only) ...")
    raw = pd.read_excel(args.raw, usecols=lambda c: str(c).upper() in needed)
    table = visit_table(raw)
    table.to_csv(cache, index=False)
names = list(GROUPS) + ["ALL12"]
grid = align(table, arrays, names)
check = alignment_check(grid, arrays, meta)
print(f"alignment check: ALL12 from raw items equals model NPIQ_SEV at {check['agree']:.1%} of "
      f"{check['visits_compared']} visits (must be ~100%)")
if not check["agree"] > 0.99:
    raise SystemExit("visit alignment failed: raw visits do not line up with the tensors; stop and check.")

alive = arrays["PI"] > 0
print("\n=== symptom groups: share of visits with any symptom (observed visits)")
print(pd.Series({g: np.nanmean(grid[g][alive] > 0) for g in names}).round(3).to_string())


def build(lag):
    p = visit_pairs(arrays, meta, dx_of, lag=lag)
    p, _ = add_composites(p, arrays, meta)
    return add_groups(p, grid, names, lag=lag)


pairs1, pairs2, pairs3 = build(1), build(2), build(3)
print(f"\npairs: lag 1 {len(pairs1)}, lag 2 {len(pairs2)}, lag 3 {len(pairs3)} "
      f"({pairs1['PATID'].nunique()} patients with lag-1 pairs)")

# 2) All pre-specified analyses
rows = []
for g in names:
    rows += level_association(pairs1, g)
    rows += level_association(pairs1, g, adjust_function=True)
    rows += change_model(pairs1, g)
    rows += change_model(pairs1, g, history=HISTORY_COVARIATES)
    rows += change_model(pairs2, g)
    rows += change_model(pairs3, g)
    rows += onset_model(pairs1, g)
    rows += onset_model(pairs1, g, decline=True)
slopes = patient_slopes(grid, arrays, meta, names)
for g in names:
    rows += slope_model(slopes, g)
res = pd.DataFrame(rows)
res.to_csv(f"outputs/behavior_groups_{args.split}.csv", index=False)


def stars(p):
    s = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    return s + ("†" if p < 0.0125 else "")


def cell(r):
    if "OR" in r and not pd.isna(r.get("OR")):
        return f"OR {r['OR']:.2f}{stars(r['p'])}"
    return f"{r['coef']:+.2f}{stars(r['p'])}"


order = ["levels", "levels+function", "change_lag1", "change_lag1+history", "change_lag2", "change_lag3",
         "onset", "onset+decline", "slopes"]
cog_terms = ["cognition", "cognitive_slope"]
c = res[res["term"].isin(cog_terms)].copy()
c["cell"] = c.apply(cell, axis=1)
tab = c.pivot(index="analysis", columns="outcome", values="cell").reindex(order)[names]
print(f"\n=== {args.split} | COGNITION -> BEHAVIOR GROUPS (per 1 SD worse cognition)")
print(tab.to_string())

e = res[res["analysis"].str.startswith("onset") & (res["term"] == "cognition")].set_index(["analysis", "outcome"])
print("\nonset events / pairs at risk:",
      {g: f"{int(e.loc[('onset', g), 'events'])}/{int(e.loc[('onset', g), 'n'])}" for g in names if ('onset', g) in e.index})

d = res[res["term"].str.startswith("cognitive_decline")].copy()
if len(d):
    d["cell"] = d.apply(cell, axis=1)
    print("\n=== onset: recent cognitive decline (previous-interval slope, per 1 SD faster), adjusted for level")
    print(d.pivot(index="term", columns="outcome", values="cell")[[g for g in names if g in d["outcome"].values]].to_string())

f = res[res["term"] == "function"].copy()
f["cell"] = f.apply(cell, axis=1)
print("\n=== same models: FUNCTION -> behavior groups (for comparison)")
print(f.pivot(index="analysis", columns="outcome", values="cell").reindex([o for o in order if o in f["analysis"].values])[names].to_string())

s = res[res["analysis"] == "slopes"].set_index("outcome")
print("\nslopes: Spearman r(MMSE decline slope, behavior slope):", s["spearman"].round(3).to_dict(),
      f"| patients: {int(s['n'].iloc[0]) if len(s) else 0}")

cl = Path(f"outputs/cross_lagged_{args.split}.csv")
if cl.exists():
    x = pd.read_csv(cl)
    b = x[(x.spec == "composite_within") & (x.group == "all") & (x.part == "between") & (x.predictor == "cognition")
          & x.outcome.isin(["NPIQ_SEV", "NPIQ_COUNT"])]
    print("\n=== between-person part, total NPI-Q (composite_within, from cross_lagged):")
    print(b[["outcome", "coef", "ci_low", "ci_high", "p"]].round(3).to_string(index=False))
print(f"\nsaved outputs/behavior_groups_{args.split}.csv")
