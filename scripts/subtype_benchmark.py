"""Step 2 of the paper plan: subtype benchmark (Aim 1).

  uv run python scripts/subtype_benchmark.py

Needs outputs/consensus_train.csv and outputs/consensus_val.csv (scripts/consensus.py) and runs J3_s1..s3.
Writes outputs/subtype_benchmark/*.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.consensus import consensus, name_subtypes, run_posteriors
from alzheimers_trajectory_mapping.data import load_meta
from alzheimers_trajectory_mapping.subtype_benchmark import (agreement, early_identification, fit_lcmm,
                                                             lcmm_posterior, lcmm_stats, match_to, odds_ratios,
                                                             online_lcmm)

parser = argparse.ArgumentParser()
parser.add_argument("--names", nargs="+", default=["J3_s1", "J3_s2", "J3_s3"])
parser.add_argument("--J", nargs="+", type=int, default=[2, 3, 4])
parser.add_argument("--starts", type=int, default=10)
parser.add_argument("--processed", default="data/processed")
args = parser.parse_args()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
log = lambda *a: print(*a, flush=True)
out = Path("outputs/subtype_benchmark")
out.mkdir(parents=True, exist_ok=True)

meta = load_meta(args.processed)
outcomes = list(meta["outcomes"])
arr = {s: dict(np.load(Path(args.processed) / f"{s}.npz", allow_pickle=True)) for s in ("train", "val")}
csv = {s: pd.read_csv(f"outputs/consensus_{s}.csv") for s in ("train", "val")}
for s in ("train", "val"):
    assert np.array_equal(csv[s]["PATID"].to_numpy(), arr[s]["PATID"]), f"consensus_{s}.csv does not match {s}.npz"

# ------------------------------------------------------------------ 1. early identification with precision
log("=== 1. Early identification of our subtypes (validation, patients with >= 5 visits) ===")
runs = [run_posteriors(f"outputs/runs/{n}", "val") for n in args.names]
c = consensus(runs)
final = csv["val"]["consensus"].to_numpy()
same = (c["hard"] == final).mean()
log(f"(recomputed consensus matches consensus_val.csv for {100 * same:.1f}% of patients)")
assert same > 0.97, "recomputed subtypes differ from consensus_val.csv; rerun scripts/consensus.py first"
names = csv["val"].groupby("consensus")["subtype_name"].first().to_dict()
n_visits = arr["val"]["PI"].sum(1).astype(int)
ours_early, ours_conf = early_identification(c["online"], final, n_visits, names)
log(ours_early.round(1).to_string())
for k in (1, 4):
    log(f"\nConfusion after {k} visit(s) (rows: final subtype):\n{ours_conf[k].to_string()}")
ours_early.to_csv(out / "early_identification_ours.csv")

# ------------------------------------------------------------------ 2. baseline odds ratios
log("\n=== 2. What at enrollment predicts membership (odds ratios; train, replicated in val) ===")
ors = odds_ratios(csv["train"], csv["val"], [
    ("steady decliner vs stable", "steady_decliner", "stable"),
    ("behavior-escalating vs stable", "behavior_escalating", "stable"),
    ("behavior-escalating vs steady decliner", "behavior_escalating", "steady_decliner")])
show = ors.assign(OR_95CI=ors.apply(lambda r: f"{r.OR_train:.2f} ({r.CI_low:.2f}-{r.CI_high:.2f})", axis=1))
log(show[["contrast", "predictor", "OR_95CI", "p_train", "OR_val", "p_val", "replicated", "n_train", "n_val"]]
    .round(4).to_string(index=False))
ors.to_csv(out / "baseline_odds_ratios.csv", index=False)

# ------------------------------------------------------------------ 3. latent class mixed model
use = [o for o in ["PSMS", "IADL", "NPIQ_SEV", "MMSE"] if o in outcomes]
idx = [outcomes.index(o) for o in use]
log(f"\n=== 3. Latent class mixed model benchmark (outcomes {use}; quadratic time; random intercepts) ===")
st_tr = lcmm_stats(arr["train"], idx)
fits = {}
for J in args.J:
    fits[J] = fit_lcmm(st_tr, J=J, starts=args.starts, seed=0)
    log(f"  J = {J}: log-likelihood {fits[J]['loglik']:.1f}, BIC {fits[J]['bic']:.1f}, "
        f"class shares {np.round(np.sort(fits[J]['pi'])[::-1], 2).tolist()}")
bic = pd.DataFrame({J: {"loglik": f["loglik"], "BIC": f["bic"]} for J, f in fits.items()}).T
bic.index.name = "J"
bic.to_csv(out / "lcmm_bic.csv")
log(f"  lowest BIC: J = {bic['BIC'].idxmin()}")

fit = fits[3]
lc, rows = {}, []
for s in ("train", "val"):
    lc[s] = lcmm_posterior(fit, lcmm_stats(arr[s], idx)).argmax(1)
lc_names = name_subtypes(csv["train"].assign(consensus=lc["train"]), 3)
for s in ("train", "val"):
    ours = csv[s]["consensus"].to_numpy()
    d = csv[s].assign(lcmm=pd.Series(lc[s]).map(lc_names).to_numpy())
    g = d.groupby("lcmm")
    prog = g[[f"{o}_per_year" for o in outcomes]].mean().join(g.size().rename("patients"))
    prog["share_%"] = 100 * prog["patients"] / len(d)
    log(f"\nLCMM classes ({s}): progression per year")
    log(prog.round(2).to_string())
    log(f"\nAgreement with our subtypes ({s}): ARI {agreement(ours, lc[s]):.3f}; "
        f"same label {100 * (match_to(ours, lc[s], 3) == ours).mean():.1f}% after matching")
    log(pd.crosstab(d["subtype_name"].rename("ours"), d["lcmm"]).to_string())
    rows.append({"split": s, "ARI_vs_ours": agreement(ours, lc[s])})
pd.DataFrame(rows).to_csv(out / "lcmm_agreement.csv", index=False)

log("\nEarly identification, LCMM (own final class; validation, patients with >= 5 visits):")
T = arr["val"]["PI"].shape[1]
lcmm_early, _ = early_identification(online_lcmm(fit, arr["val"], idx, T), lc["val"], n_visits, lc_names)
log(lcmm_early.round(1).to_string())
lcmm_early.to_csv(out / "early_identification_lcmm.csv")

log("\nSide by side (accuracy %, recall % of the behavior-escalating / fastest-worsening group):")
side = pd.DataFrame({"ours_accuracy": ours_early["accuracy_%"], "LCMM_accuracy": lcmm_early["accuracy_%"],
                     "ours_behavior_esc_recall": ours_early["behavior_escalating_recall_%"],
                     "LCMM_behavior_esc_recall": lcmm_early["behavior_escalating_recall_%"],
                     "ours_behavior_esc_PPV": ours_early["behavior_escalating_PPV_%"],
                     "LCMM_behavior_esc_PPV": lcmm_early["behavior_escalating_PPV_%"]})
log(side.round(1).to_string())
side.to_csv(out / "early_identification_side_by_side.csv")
log("\nSaved outputs/subtype_benchmark/")
