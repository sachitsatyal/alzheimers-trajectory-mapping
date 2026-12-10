"""Phase 3 step 1: multi-year forecasts from trained models (no retraining), D32.

  uv run python scripts/horizons.py --names J3_s1 J3_s2 J3_s3
  uv run python scripts/horizons.py --names J3_s1 J3_s2 J3_s3 --scramble          # + ABC map per horizon

For each run and horizon h (1, 2, 3 visits ahead; forecast made at visit t from data up to t):
CRPS vs probabilistic LOCF (training change distribution at the same horizon), MAE vs LOCF and
vs personal linear trend, 90% coverage. Mean (sd) over runs. h = 1 must match evaluate.py.
--scramble: diagnosis-matched scramble test (no-CDR domain inputs, 5 repeats) per horizon;
% CRPS increase and change in CRPS points, mean ± sd over runs; * = mean > 2 sd.
Saved: outputs/horizons/<run>_<split>_summary.csv, <run>_<split>_scramble.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.abc_groups import split_tensors
from alzheimers_trajectory_mapping.evaluate import load_run
from alzheimers_trajectory_mapping.horizons import (abc_map_horizons, horizon_forecasts, score_baselines,
                                                    summarize_horizons)

parser = argparse.ArgumentParser()
parser.add_argument("--names", nargs="+", required=True)
parser.add_argument("--split", default="val")
parser.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3])
parser.add_argument("--samples", type=int, default=32)
parser.add_argument("--scramble", action="store_true")
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--variant", default="no_cdr", choices=["main", "no_cdr", "scores_only"])
args = parser.parse_args()
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)
OUT = ["PSMS", "IADL", "NPIQ_SEV", "NPIQ_COUNT", "MMSE"]
out_dir = Path("outputs/horizons")
out_dir.mkdir(parents=True, exist_ok=True)

# 1) Accuracy per horizon
frames = []
for name in args.names:
    path = out_dir / f"{name}_{args.split}_summary.csv"
    if path.exists():
        print(f"{name}: loading {path}")
        frames.append(pd.read_csv(path))
        continue
    print(f"{name}: forecasting horizons {args.horizons} ...", flush=True)
    model, cfg, meta, device = load_run(f"outputs/runs/{name}")
    tensors, _ = split_tensors(cfg["data"]["processed_dir"], args.split)
    train = dict(np.load(Path(cfg["data"]["processed_dir"]) / "train.npz"))
    df = horizon_forecasts(model, tensors, device, tuple(args.horizons), args.samples, keep_pmf=True)
    summ = summarize_horizons(score_baselines(df, train, meta)).assign(run=name)
    summ.to_csv(path, index=False)
    frames.append(summ)
allruns = pd.concat(frames, ignore_index=True)
cols = ["forecasts", "gap_median", "CRPS_model", "CRPS_LOCFprob", "CRPS_gain_%", "MAE_model", "MAE_LOCF",
        "MAE_trend", "cover90_model", "cover90_LOCFprob"]
mean = allruns.groupby(["outcome", "h"])[cols].mean()
sd = allruns.groupby(["outcome", "h"])[["CRPS_model", "CRPS_gain_%"]].std()
mean["CRPS_model_sd"], mean["gain_sd"] = sd["CRPS_model"], sd["CRPS_gain_%"]
mean = mean.reindex(pd.MultiIndex.from_product([OUT, args.horizons], names=["outcome", "h"])).dropna(how="all")
print(f"\n=== {args.split} | ACCURACY BY HORIZON (mean over {len(args.names)} runs; gap in years)")
print(mean[["forecasts", "gap_median", "CRPS_model", "CRPS_model_sd", "CRPS_LOCFprob", "CRPS_gain_%", "gain_sd",
            "MAE_model", "MAE_LOCF", "MAE_trend", "cover90_model", "cover90_LOCFprob"]].round(3).to_string())
g = mean["CRPS_gain_%"].unstack("h")
print("\nCRPS gain over probabilistic LOCF (%), by horizon:\n" + g.round(1).to_string())

# 2) ABC map per horizon (scramble test)
if args.scramble:
    cons = pd.read_csv(f"outputs/consensus_{args.split}.csv")
    dx_of = dict(zip(cons["PATID"], cons["baseline_dx"]))
    scr = []
    for name in args.names:
        path = out_dir / f"{name}_{args.split}_{args.variant}_scramble.csv"
        if path.exists():
            print(f"{name}: loading {path}")
            scr.append(pd.read_csv(path))
            continue
        print(f"{name}: scramble test ({args.repeats} repeats x 3 domains x {len(args.horizons)} horizons) ...",
              flush=True)
        long = abc_map_horizons(f"outputs/runs/{name}", args.split, dx_of, tuple(args.horizons), args.repeats,
                                args.variant, args.samples).assign(run=name)
        long.to_csv(path, index=False)
        scr.append(long)
    long = pd.concat(scr, ignore_index=True)
    for value, label, fmt in [("pct", "% CRPS increase", "{:.1f}"), ("abs_change", "change in CRPS points", "{:.3f}")]:
        per_run = long.groupby(["run", "history", "outcome", "h"])[value].mean().reset_index()
        m = per_run.groupby(["history", "outcome", "h"])[value].mean().unstack("h")
        s = per_run.groupby(["history", "outcome", "h"])[value].std().unstack("h")
        cell = m.map(fmt.format) + " ± " + s.map(fmt.format) + (m > 2 * s).replace({True: "*", False: ""})
        cell = cell.reindex(pd.MultiIndex.from_product([["A", "B", "C"], OUT], names=["history", "outcome"]))
        print(f"\n=== {args.split} | SCRAMBLE TEST BY HORIZON ({args.variant}, diagnosis-matched): {label}")
        print("rows: whose history was swapped -> which forecast; columns: horizon (visits ahead)")
        print(cell.dropna(how="all").to_string())
