"""All six ABC links in one pre-specified table (PROJECT_LOG D36).

  uv run python scripts/all_links.py
  uv run python scripts/all_links.py --model-runs MH_s1 MH_s2 MH_s3     # default

Needs: data/processed/{train,val}.npz + meta.json, outputs/consensus_{train,val}.csv,
data/processed/behavior_raw_v2.csv (written by scripts/behavior_checks.py) and, for the model
column, outputs/horizons/<run>_val_no_cdr_scramble.csv (written by scripts/horizons.py --scramble).

Prints (1) the verdict table: one row per directed link on its primary outcome, (2) the
direction table: forward vs reverse for each pair of domains, on the same standardized scale,
(3) every link on every outcome. Standardized = coefficient per 1 SD worse source level / SD of
the outcome change. Stars: * p<0.05 ** p<0.01 *** p<0.001; † = p < 0.05/12 (Bonferroni, train).
Saved: outputs/all_links_estimates.csv, outputs/all_links_verdicts.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from alzheimers_trajectory_mapping.all_links import (ALPHA_TRAIN, LETTER, LINKS, PRIMARY, link_estimates,
                                                     model_links, verdicts)
from alzheimers_trajectory_mapping.behavior_checks import add_now_next, feature_raw
from alzheimers_trajectory_mapping.behavior_groups import align
from alzheimers_trajectory_mapping.cross_lagged import HISTORY_COVARIATES, add_composites, visit_pairs

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--model-runs", nargs="+", default=["MH_s1", "MH_s2", "MH_s3"])
parser.add_argument("--tag", default="", help="suffix for the output files (e.g. synthetic_links), so real results are kept")
args = parser.parse_args()
TAG = f"_{args.tag}" if args.tag else ""
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)

processed = Path(yaml.safe_load(open(args.config))["data"]["processed_dir"])
meta = json.loads((processed / "meta.json").read_text())
cache = processed / "behavior_raw_v2.csv"
if not cache.exists():
    raise SystemExit(f"{cache} not found: run scripts/behavior_checks.py once first (it writes this file).")
table = pd.read_csv(cache)
COV = {"ANTIDEMENTIA_NOW": "A43_ADMEDNOW", "DX_DEPRESSION": "D1_DEP", "PSYCH_HISTORY": "A5_PSYCDIS"}


def build(split):
    arrays = dict(np.load(processed / f"{split}.npz", allow_pickle=True))
    cons = pd.read_csv(f"outputs/consensus_{split}.csv")
    dx_of = dict(zip(cons["PATID"], cons["baseline_dx"]))
    informant = align(table, arrays, ["INFORMANT"])["INFORMANT"]
    feats = {k: feature_raw(arrays, meta, v) for k, v in COV.items()}
    out = {}
    for lag in (1, 2):
        p = visit_pairs(arrays, meta, dx_of, lag=lag)
        p, _ = add_composites(p, arrays, meta)
        p = add_now_next(p, informant, "INFORMANT", lag)
        for k, g in feats.items():
            if g is not None:
                p = add_now_next(p, np.round(g), k, lag)
        out[lag] = p
    covs = [f"{k}_now" for k, g in feats.items() if g is not None]
    return out, covs


rows = []
for split in ("train", "val"):
    pairs, covs = build(split)
    p1, p2 = pairs[1], pairs[2]
    same1 = p1[p1["INFORMANT_now"].notna() & (p1["INFORMANT_now"] == p1["INFORMANT_next"])]
    for label, d, extra in [("lag1+history", p1, HISTORY_COVARIATES), ("lag2", p2, []),
                            ("lag1+history|same_informant", same1, HISTORY_COVARIATES),
                            ("lag1+history|meds", p1, HISTORY_COVARIATES + covs)]:
        rows.append(link_estimates(d, extra, label=label).assign(split=split))
    print(f"{split}: lag-1 pairs {len(p1)}, lag-2 pairs {len(p2)}, same-informant {len(same1)}; covariates {covs}")
est = pd.concat(rows, ignore_index=True)
est.to_csv(f"outputs/all_links{TAG}_estimates.csv", index=False)

scr = [pd.read_csv(f) for r in args.model_runs
       if (f := Path(f"outputs/horizons/{r}_val_no_cdr_scramble.csv")).exists()]
model = model_links(pd.concat(scr, ignore_index=True)) if scr else None
if model is None:
    print("note: no multi-horizon scramble files found -> model column empty")

train, val = est[est.split == "train"], est[est.split == "val"]
sens = train[train.analysis.str.contains(r"\|")]
ver = verdicts(train, val, sens, model)
ver.to_csv(f"outputs/all_links{TAG}_verdicts.csv", index=False)


def stars(p, bonf=False):
    s = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    return s + ("†" if bonf and p < ALPHA_TRAIN else "")


def cell(s, o, a, std=True):
    t = train[(train.source == s) & (train.outcome == o) & (train.analysis == a)]
    v = val[(val.source == s) & (val.outcome == o) & (val.analysis == a)]
    if t.empty or v.empty:
        return "-"
    k = "std" if std else "coef"
    t, v = t.iloc[0], v.iloc[0]
    return f"{t[k]:+.3f}{stars(t.p, True)} → {v[k]:+.3f}{stars(v.p)}"


def mcell(s, o):
    if model is None:
        return "-"
    m = model[(model.source == s) & (model.outcome == o)].sort_values("h")
    return " / ".join(f"{r.pct:.1f}{'*' if r.signal else ''}" for r in m.itertuples())


lines = []
for (s, t), v in zip(LINKS, ver.itertuples()):
    o = PRIMARY[t]
    sens_cells = []
    for a in ("lag1+history|same_informant", "lag1+history|meds"):
        x = sens[(sens.source == s) & (sens.outcome == o) & (sens.analysis == a)]
        sens_cells.append(f"{x.iloc[0]['std']:+.3f}" if len(x) else "-")
    lines.append({"link": f"{LETTER[s]} {s} -> {LETTER[t]} {t}", "outcome": o,
                  "1 visit + history (train → val)": cell(s, o, "lag1+history"),
                  "2 visits (train → val)": cell(s, o, "lag2"),
                  "same informant / + meds (train)": " / ".join(sens_cells),
                  "model % h1/h2/h3": mcell(s, o), "verdict": v.verdict})
print("\n=== ALL SIX LINKS (primary outcome; standardized; verdict by the D36 rule)")
print(pd.DataFrame(lines).to_string(index=False))

print("\n=== DIRECTION: forward vs reverse on the same scale (standardized, 2 visits, train → val)")
dl = []
for a, b in [("cognition", "function"), ("cognition", "behavior"), ("function", "behavior")]:
    dl.append({"pair": f"{a} / {b}",
               f"{a} -> {b} ({PRIMARY[b]})": cell(a, PRIMARY[b], "lag2"),
               f"{b} -> {a} ({PRIMARY[a]})": cell(b, PRIMARY[a], "lag2")})
for r in dl:
    print("  " + " | ".join(f"{k}: {v}" for k, v in r.items()))

print("\n=== EVERY LINK ON EVERY OUTCOME (standardized, train → val)")
full = []
for s, t in LINKS:
    for o in est[(est.source == s) & (est.target == t)].outcome.unique():
        full.append({"link": f"{s} -> {t}", "outcome": o, "lag1+history": cell(s, o, "lag1+history"),
                     "lag2": cell(s, o, "lag2"), "model % h1/h2/h3": mcell(s, o)})
print(pd.DataFrame(full).to_string(index=False))
print("\nverdict components:\n" + ver.to_string(index=False))
print(f"\nsaved outputs/all_links{TAG}_estimates.csv, outputs/all_links{TAG}_verdicts.csv")
