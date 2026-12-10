"""Strengthening checks for cognition -> behavior (pre-specified in PROJECT_LOG D29).

  uv run python scripts/behavior_checks.py                 # train split
  uv run python scripts/behavior_checks.py --split val     # replication

Needs outputs/consensus_<split>.csv (baseline diagnosis) and the raw TARCC file (NPI-Q items,
informant and prescription names; cached in data/processed/behavior_raw_v2.csv).

1 DIRECTION    forward (cognition -> group change) vs reverse (group -> MMSE change), lag 1 with
               history (primary) and lag 2; standardized = coefficient / SD of the outcome's change.
               Conversion to dementia among non-demented visits ~ each behavior group.
2 SENSITIVITY  forward primary models (+history lag 1, lag 2, onset) with medication/psychiatric
               covariates, on same-informant pairs, and within each baseline diagnosis.
3 ONSET CURVES MMSE around the first visit with each symptom group vs matched never-symptom
               patients -> outputs/figures/onset_aligned_<split>.png (+ aggregated CSV).
Stars: * p<0.05 ** p<0.01 *** p<0.001; † = p < 0.0125 (4 groups).
Saved: outputs/behavior_checks_<split>.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from alzheimers_trajectory_mapping.behavior_checks import (DRUG_CLASSES, add_now_next, conversion_model,
                                                           feature_raw, medication_flags, onset_aligned,
                                                           onset_summary, reverse_model)
from alzheimers_trajectory_mapping.behavior_groups import (GROUPS, add_groups, align, alignment_check, change_model,
                                                           onset_model, visit_table)
from alzheimers_trajectory_mapping.cross_lagged import HISTORY_COVARIATES, add_composites, visit_pairs
from alzheimers_trajectory_mapping.outcomes import NPI_INFORMANT, NPI_SYMPTOMS

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="train")
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--raw", default="data/raw/TARCC_Main_Data.xlsx")
parser.add_argument("--no-figure", action="store_true")
args = parser.parse_args()
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)

processed = Path(yaml.safe_load(open(args.config))["data"]["processed_dir"])
meta = json.loads((processed / "meta.json").read_text())
arrays = dict(np.load(processed / f"{args.split}.npz", allow_pickle=True))
cons = pd.read_csv(f"outputs/consensus_{args.split}.csv")
dx_of = dict(zip(cons["PATID"], cons["baseline_dx"]))

# Raw: NPI-Q items + informant + prescription names (cached)
cache = processed / "behavior_raw_v2.csv"
med_cols = ["A41_PMA", "A41_PMB", "A41_PMC", "A41_PMD"]
if cache.exists():
    table = pd.read_csv(cache)
else:
    needed = ({"PATID", "VISIT", NPI_INFORMANT} | {f"B5_{s}" for s in NPI_SYMPTOMS}
              | {f"B5_{s}SEV" for s in NPI_SYMPTOMS} | set(med_cols))
    print(f"reading {args.raw} (NPI-Q, informant, prescription names) ...")
    raw = pd.read_excel(args.raw, usecols=lambda c: str(c).upper() in needed)
    raw.columns = [str(c).upper() for c in raw.columns]
    meds = medication_flags(raw, [c for c in med_cols if c in raw])
    table = visit_table(pd.concat([raw, meds], axis=1))
    order = raw.assign(**meds).sort_values(["PATID", "VISIT"])
    for c in DRUG_CLASSES:
        table[c] = order[c].to_numpy()
    table.to_csv(cache, index=False)
names = list(GROUPS) + ["ALL12"]
med_names = list(DRUG_CLASSES)
grid = align(table, arrays, names + ["INFORMANT"] + med_names)
check = alignment_check(grid, arrays, meta)
print(f"alignment check: {check['agree']:.1%} of {check['visits_compared']} visits")
if not check["agree"] > 0.99:
    raise SystemExit("visit alignment failed; stop and check.")
alive = arrays["PI"] > 0
rec = ~np.isnan(grid["ANTIPSYCHOTIC"]) & alive
print(f"visits with >= 1 recorded prescription name: {rec.mean() / alive.mean():.1%}; among them: " +
      ", ".join(f"{c} {np.nanmean(grid[c][rec]):.1%}" for c in med_names))

# Covariates from the model inputs (unstandardized)
inputs = {"ANTIDEMENTIA_NOW": "A43_ADMEDNOW", "DX_DEPRESSION": "D1_DEP", "DX_OTHER_PSYCH": "D1_OTHPSY",
          "PSYCH_HISTORY": "A5_PSYCDIS", "DEMENTED": "D1_DEMENTED"}
feat = {k: feature_raw(arrays, meta, v) for k, v in inputs.items()}
feat = {k: (None if v is None else np.round(v)) for k, v in feat.items()}   # binary inputs
missing = [inputs[k] for k, v in feat.items() if v is None]
if missing:
    print("note: inputs not found and skipped:", missing)


def build(lag):
    p = visit_pairs(arrays, meta, dx_of, lag=lag)
    p, _ = add_composites(p, arrays, meta)
    p = add_groups(p, grid, names, lag=lag)
    for k, g in list(feat.items()) + [(c, grid[c]) for c in med_names + ["INFORMANT"]]:
        if g is not None:
            p = add_now_next(p, g, k, lag)
    # psychotropic flags: 0 when no name recorded (partial capture; see D29)
    for c in med_names:
        p[f"{c}_now"] = p[f"{c}_now"].fillna(0.0)
    return p


p1, p2 = build(1), build(2)
H = HISTORY_COVARIATES
rows = []

# 1) Direction
for g in names:
    rows += change_model(p1, g, history=H)
    rows += change_model(p2, g)
    rows += reverse_model(p1, g, history=H)
    rows += reverse_model(p2, g)
    if feat["DEMENTED"] is not None:
        rows += conversion_model(p1, g)

# 2) Sensitivity of the forward models
cov = [f"{k}_now" for k in ["ANTIDEMENTIA_NOW", "DX_DEPRESSION", "DX_OTHER_PSYCH", "PSYCH_HISTORY"] if feat[k] is not None]
cov += [f"{c}_now" for c in med_names if c != "ANTIDEMENTIA_NAME"]
same1 = p1[p1["INFORMANT_now"].notna() & (p1["INFORMANT_now"] == p1["INFORMANT_next"])]
same2 = p2[p2["INFORMANT_now"].notna() & (p2["INFORMANT_now"] == p2["INFORMANT_next"])]
print(f"same-informant pairs: lag 1 {len(same1)}/{len(p1)}, lag 2 {len(same2)}/{len(p2)}")
for g in names:
    rows += onset_model(p1, g)
    rows += change_model(p1, g, history=H, extra=cov, label="|meds")
    rows += change_model(p2, g, extra=cov, label="|meds")
    rows += onset_model(p1, g, extra=cov, label="|meds")
    rows += change_model(same1, g, history=H, label="|same_informant")
    rows += change_model(same2, g, label="|same_informant")
    rows += onset_model(same1, g, label="|same_informant")
    for dx in ["normal", "MCI/other", "dementia"]:
        s1, s2 = p1[p1["dx"] == dx], p2[p2["dx"] == dx]
        rows += change_model(s1, g, history=H, label=f"|dx={dx}")
        rows += change_model(s2, g, label=f"|dx={dx}")
        rows += onset_model(s1, g, label=f"|dx={dx}")
res = pd.DataFrame(rows)
res.to_csv(f"outputs/behavior_checks_{args.split}.csv", index=False)


def stars(p):
    return ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "") + ("†" if p < 0.0125 else "")


def fmt(r, std=False):
    if not pd.isna(r.get("OR", np.nan)):
        return f"OR {r['OR']:.2f}{stars(r['p'])}"
    v = r["coef"] / r["dep_sd"] if std else r["coef"]
    return f"{v:+.3f}{stars(r['p'])}" if std else f"{v:+.2f}{stars(r['p'])}"


def table(df, term, std=False, order=None):
    x = df[df["term"] == term].copy()
    if x.empty:
        return "(none)"
    x["cell"] = x.apply(lambda r: fmt(r, std), axis=1)
    t = x.pivot(index="analysis", columns="outcome", values="cell")
    t = t.reindex([o for o in (order or t.index) if o in t.index])
    return t[[n for n in names if n in t.columns]].to_string()


print(f"\n=== {args.split} | 1) DIRECTION, standardized (coefficient / SD of outcome change, per 1 SD worse predictor)")
fw = res[res["analysis"].isin(["change_lag1+history", "change_lag2"])]
rv = res[res["analysis"].str.startswith("reverse")]
print("forward: cognition -> behavior group change")
print(table(fw, "cognition", std=True, order=["change_lag1+history", "change_lag2"]))
print("reverse: behavior group -> MMSE change (worse = +)")
print(table(rv, "behavior", std=True, order=["reverse_lag1+history", "reverse_lag2"]))
print("raw reverse coefficients (MMSE points per 1 SD more symptoms):")
print(table(rv, "behavior", order=["reverse_lag1+history", "reverse_lag2"]))
cv = res[res["analysis"] == "conversion"]
if len(cv):
    print("\nconversion to dementia at the next visit (non-demented visits), OR per 1 SD:")
    cc = cv.assign(cell=cv.apply(fmt, axis=1)).pivot(index="term", columns="outcome", values="cell")
    print(cc.reindex(["behavior", "cognition", "function"])[[n for n in names if n in cc.columns]].to_string())
    e = cv[cv["term"] == "behavior"].iloc[0]
    print(f"  events / visits at risk: {int(e['events'])}/{int(e['n'])}")

print(f"\n=== {args.split} | 2) SENSITIVITY of the forward cognition effect (raw units; onset = OR)")
base = ["change_lag1+history", "change_lag2", "onset"]
order = []
for b in base:
    order += [b] + [b + s for s in ["|meds", "|same_informant", "|dx=normal", "|dx=MCI/other", "|dx=dementia"]]
print(table(res, "cognition", order=order))
n = res[res["term"] == "cognition"].pivot_table(index="analysis", columns="outcome", values="n").reindex(order)
print("\npairs per row (ALL12):", n["ALL12"].dropna().astype(int).to_dict() if "ALL12" in n else {})

# 3) Onset-aligned MMSE curves (risk-set controls = primary, D31; "never" controls for comparison)
k = list(meta["outcomes"]).index("MMSE")
mmse = np.where(arrays["MU"][..., k] > 0, arrays["Y"][..., k] + meta["outcomes"]["MMSE"]["low"], np.nan)
patids = np.asarray(arrays["PATID"])


def summarize_curves(long, g):
    long = long.copy()
    ref = long[long.rel == -1].set_index(["role", "pair"])["MMSE"]
    long["CHANGE"] = long["MMSE"] - pd.Series(list(zip(long.role, long.pair))).map(ref).to_numpy()
    out = []
    for col in ["MMSE", "CHANGE"]:
        a = long.dropna(subset=[col]).groupby(["role", "rel"])[col].agg(["mean", "std", "count"]).reset_index()
        a["se"] = a["std"] / np.sqrt(a["count"])
        out.append(a.assign(group=g, measure=col))
    return pd.concat(out)


curves, summ = [], []
for scheme in ["risk_set", "never"]:
    for g in list(GROUPS):
        long = onset_aligned(grid[g], mmse, alive, patids, dx_of, controls=scheme)
        summ.append({"controls": scheme, "group": g, **onset_summary(long)})
        if scheme == "risk_set" and not long.empty:
            curves.append(summarize_curves(long, g))
print(f"\n=== {args.split} | 3) ONSET-ALIGNED MMSE (case - matched control; negative = cases worse)")
print("primary = risk_set controls (symptom-free up to the matched visit); never = original D29 controls (biased)")
print(pd.DataFrame(summ).round(3).to_string(index=False))
Path("outputs/figures").mkdir(parents=True, exist_ok=True)
if curves:
    cur = pd.concat(curves)
    cur.to_csv(f"outputs/figures/onset_aligned_{args.split}.csv", index=False)
    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.6), sharey="row", sharex=True)
        style = {"case": ("#eb6834", "symptom first appears at 0"),
                 "control": ("#7a7a7a", "matched: symptom-free up to 0")}
        for col, g in enumerate(GROUPS):
            for row, measure in enumerate(["MMSE", "CHANGE"]):
                ax = axes[row, col]
                for role, (color, label) in style.items():
                    c = cur[(cur.group == g) & (cur.role == role) & (cur.measure == measure) & (cur["count"] >= 20)]
                    ax.plot(c["rel"], c["mean"], color=color, lw=2, marker="o", ms=4, label=label)
                    ax.fill_between(c["rel"], c["mean"] - 1.96 * c["se"], c["mean"] + 1.96 * c["se"],
                                    color=color, alpha=0.15, lw=0)
                ax.axvline(0, color="#bbbbbb", ls="--", lw=1)
                if measure == "CHANGE":
                    ax.axhline(0, color="#dddddd", lw=1)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", color="#eeeeee")
                if row == 0:
                    n = int(cur[(cur.group == g) & (cur.role == "case") & (cur.measure == "MMSE") & (cur.rel == 0)]["count"].sum())
                    ax.set_title(f"{g.capitalize()} (n = {n} cases)", fontsize=11)
                else:
                    ax.set_xlabel("visits relative to onset (~1 year apart)")
        axes[0, 0].set_ylabel("MMSE (mean, 95% CI)")
        axes[1, 0].set_ylabel("MMSE change from visit -1")
        axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
        fig.suptitle(f"MMSE around the first appearance of each symptom group ({args.split}; points with n >= 20)",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(f"outputs/figures/onset_aligned_{args.split}.png", dpi=200)
        print(f"saved outputs/figures/onset_aligned_{args.split}.png")
print(f"saved outputs/behavior_checks_{args.split}.csv")
