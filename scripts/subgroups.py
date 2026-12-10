"""Step 4: forecast accuracy by sex, Hispanic ethnicity, race, education, age, APOE e4 and diagnosis at entry
(validation patients), D48.

  uv run python scripts/subgroups.py
Next visit: J3_s1..s3 (h = 1). Three visits ahead: MH_s1..s3 (h = 3). Per-forecast scores are averaged over the
three seeds; CRPS reduction vs probabilistic LOCF with 95% bootstrap intervals over patients; 90% coverage.
Writes outputs/subgroups/subgroups_<model>_h<h>.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.abc_groups import split_tensors
from alzheimers_trajectory_mapping.evaluate import load_run
from alzheimers_trajectory_mapping.horizons import horizon_forecasts, score_baselines
from alzheimers_trajectory_mapping.subgroups import static_group, subgroup_table

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
out = Path("outputs/subgroups")
out.mkdir(parents=True, exist_ok=True)
SETS = [("J3", 1), ("MH", 3)]

cons = pd.read_csv("outputs/consensus_val.csv")
for prefix, h in SETS:
    path = out / f"subgroups_{prefix}_h{h}.csv"
    seeds = []
    for s in (1, 2, 3):
        model, cfg, meta, device = load_run(f"outputs/runs/{prefix}_s{s}")
        tensors, patid = split_tensors(cfg["data"]["processed_dir"], "val")
        train = dict(np.load(Path(cfg["data"]["processed_dir"]) / "train.npz"))
        df = score_baselines(horizon_forecasts(model, tensors, device, (h,), 32, keep_pmf=True), train, meta)
        seeds.append(df[["patient", "t", "h", "outcome", "crps", "base_crps", "covered"]])
        print(f"{prefix}_s{s}: {len(df)} forecasts at h = {h}", flush=True)
    rows = (pd.concat(seeds).groupby(["patient", "t", "h", "outcome"], as_index=False)
            [["crps", "base_crps", "covered"]].mean())
    S = tensors["S"].cpu().numpy()
    sex = static_group(S, meta, "A1_SEX", {1.0: "male", 0.0: "female"})
    hl = meta["static_levels"]["A1_HISPANIC"]
    hisp_map = {1.0: "Hispanic", 0.0: "non-Hispanic"} if 0.0 in hl else {1.0: "Hispanic", 2.0: "non-Hispanic"}
    hisp = static_group(S, meta, "A1_HISPANIC", hisp_map)
    dx = cons.set_index("PATID").loc[patid, "baseline_dx"].to_numpy()
    print("  static levels: sex", meta["static_levels"]["A1_SEX"], "| Hispanic", meta["static_levels"]["A1_HISPANIC"])
    if "A1_RACE" in meta["static_columns"]:
        print("  race levels:", meta["static_levels"]["A1_RACE"])
    # race (static; codebook: 1 White, 2 Black or African American, 3/4/5/50 other groups, 99 unknown)
    race = static_group(S, meta, "A1_RACE", {1.0: "White", 2.0: "Black", 3.0: "other race", 4.0: "other race",
                                             5.0: "other race", 50.0: "other race"})
    # education in years at entry (demographic input, un-standardized)
    X, M = tensors["X"][:, 0].cpu().numpy(), tensors["M"][:, 0].cpu().numpy()
    cols = [c.upper() for c in meta["feature_columns"]]
    e = cols.index("A1_EDUC") if "A1_EDUC" in cols else None
    if e is not None:
        name = meta["feature_columns"][e]
        years = X[:, e] * meta["standardizer"]["std"][name] + meta["standardizer"]["mean"][name]
        educ = np.where(M[:, e] > 0, np.where(years <= 12, "<=12 years", np.where(years <= 15, "13-15 years",
                                                                                  ">=16 years")), "unknown")
        print(f"  education column: {name}")
    else:
        educ = np.full(len(S), "unknown", dtype=object)
    def onehot_group(var, labels):
        """Level at the first visit from one-hot inputs named '<var>=<code>' (un-standardized when needed)."""
        idx = [i for i, c in enumerate(meta["feature_columns"]) if c.upper().startswith(var.upper() + "=")]
        if not idx:
            return np.full(len(S), "unknown", dtype=object)
        vals = []
        for i in idx:
            name = meta["feature_columns"][i]
            m_, s_ = meta["standardizer"]["mean"].get(name), meta["standardizer"]["std"].get(name)
            vals.append(X[:, i] * s_ + m_ if m_ is not None and s_ else X[:, i])
        vals = np.stack(vals, 1)
        codes = np.array([int(meta["feature_columns"][i].split("=")[1]) for i in idx])
        seen = (M[:, idx] > 0).any(1) & (vals.max(1) > 0.5)
        return np.where(seen, [labels.get(cd, "unknown") for cd in codes[vals.argmax(1)]], "unknown")

    language = onehot_group("A1_PRIMLANG", {1: "English", 2: "Spanish"})
    living = onehot_group("A1_LIVSIT", {1: "lives alone", 2: "lives with others", 3: "lives with others",
                                        4: "lives with others"})
    c = cons.set_index("PATID").loc[patid]
    age = np.select([c["age"] < 70, c["age"] < 80, c["age"] >= 80], ["<70", "70-79", ">=80"], "unknown")
    apoe = np.select([c["apoe_e4_carrier"] == 1, c["apoe_e4_carrier"] == 0], ["e4 carrier", "no e4"], "unknown")
    groups = {"sex": sex, "ethnicity": hisp, "language": language, "race": race, "education": educ,
              "living": living, "age": age, "APOE": apoe, "diagnosis": dx}
    for k, v in groups.items():
        rows[k] = np.asarray(v, dtype=object)[rows["patient"]]
        print(f"  {k}: {dict(pd.Series(v).value_counts())}")
    print("  ethnicity x language (patients):\n" + pd.crosstab(pd.Series(hisp, name="ethnicity"),
                                                              pd.Series(language, name="language")).to_string())
    t = subgroup_table(rows, list(groups))
    t.to_csv(path, index=False)
    label = "next visit, J3" if h == 1 else f"{h} visits ahead, MH"
    print(f"\n=== {label}: CRPS reduction vs probabilistic LOCF (%), [95% CI], coverage; ! = flagged (D48)")
    t["cell"] = (t["gain_%"].map("{:.0f}".format) + " [" + t["gain_lo"].map("{:.0f}".format) + ", "
                 + t["gain_hi"].map("{:.0f}".format) + "] " + t["cover90"].map("{:.2f}".format)
                 + np.where(t["flag"], " !", ""))
    wide = t.pivot_table(index=["grouping", "group"], columns="outcome", values="cell", aggfunc="first")
    pats = t.groupby(["grouping", "group"])["patients"].max().rename("patients")
    order = ["all", "sex", "ethnicity", "language", "race", "education", "living", "age", "APOE", "diagnosis"]
    wide = wide.join(pats).reindex(sorted(wide.index, key=lambda i: (order.index(i[0]), i[1])))
    print(wide[["patients", "PSMS", "IADL", "NPIQ_SEV", "NPIQ_COUNT", "MMSE"]].to_string())
    print(f"  flagged: {int(t['flag'].sum())} of {len(t)} subgroup x outcome cells")
print("\nSaved outputs/subgroups/")
