"""Step 1 of the paper plan: stronger baselines on the same forecasts as the model (1-3 visits ahead).

  uv run python scripts/strong_baselines.py                       # GBM, LMM and GRU, 3 seeds, validation
  uv run python scripts/strong_baselines.py --methods gbm lmm     # only some
  uv run python scripts/strong_baselines.py --methods gru --seeds 0

Results are cached per method and seed in outputs/baselines/ (delete a file to rerun it).
The final table compares CRPS, median MAE and 90% coverage with our models (J3 = one-step model,
MH = multi-horizon model; from outputs/horizons/<run>_<split>_summary.csv) and probabilistic LOCF,
mean (sd) over seeds. A check confirms every method was scored on the same number of forecasts.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.data import load_meta
from alzheimers_trajectory_mapping.strong_baselines import (find_age_column, gbm_forecasts, lmm_forecasts,
                                                            summarize)

parser = argparse.ArgumentParser()
parser.add_argument("--methods", nargs="+", default=["gbm", "lmm", "gru"], choices=["gbm", "lmm", "gru"])
parser.add_argument("--split", default="val")
parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
parser.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3])
parser.add_argument("--processed", default="data/processed")
parser.add_argument("--models", nargs="+", default=["J3", "MH"], help="run prefixes of our models (_s1.._s3)")
parser.add_argument("--allow-cpu", action="store_true")
args = parser.parse_args()
assert args.split != "test", "the test split is used once, at the end, by a separate step"
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)
log = lambda *a: print(*a, flush=True)

OUT = ["PSMS", "IADL", "NPIQ_SEV", "NPIQ_COUNT", "MMSE"]
out_dir = Path("outputs/baselines")
out_dir.mkdir(parents=True, exist_ok=True)
meta = load_meta(args.processed)
names = list(meta["outcomes"])
n_list = [int(meta["outcomes"][k]["n"]) for k in names]
load = lambda split: dict(np.load(Path(args.processed) / f"{split}.npz", allow_pickle=True))
train, target = load("train"), load(args.split)
H = tuple(args.horizons)

summaries = []
for method in args.methods:
    seeds = [0] if method == "lmm" else args.seeds          # the mixed model has no randomness
    for seed in seeds:
        path = out_dir / f"{method}_s{seed}_{args.split}_summary.csv"
        if path.exists():
            log(f"{method} seed {seed}: loading {path}")
            summaries.append(pd.read_csv(path))
            continue
        log(f"\n=== {method.upper()} seed {seed} ===")
        if method == "gbm":
            rows = gbm_forecasts(train, target, n_list, names, H, seed=seed, log=log)
        elif method == "lmm":
            age_col = find_age_column(meta)
            log(f"  age column: {meta['feature_columns'][age_col] if age_col is not None else 'none found'}")
            rows = lmm_forecasts(train, target, n_list, names, age_col, H, log=log)
        else:
            import torch
            from alzheimers_trajectory_mapping.data import TARCCSequences
            from alzheimers_trajectory_mapping.gru_baseline import gru_forecasts, train_gru
            device = "cuda" if torch.cuda.is_available() else "cpu"
            log(f"  device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
            if device == "cpu" and not args.allow_cpu:
                sys.exit("No GPU visible. Sign in again to the workstation (do not just reconnect), or pass --allow-cpu.")
            tr = TARCCSequences(args.processed, "train").tensors
            va = TARCCSequences(args.processed, "val").tensors
            te = va if args.split == "val" else TARCCSequences(args.processed, args.split).tensors
            model, hist = train_gru(meta, tr, va, device, seed=seed, horizons=H, log=log)
            hist.to_csv(out_dir / f"gru_s{seed}_history.csv", index=False)
            torch.save(model.state_dict(), out_dir / f"gru_s{seed}.pt")
            rows = gru_forecasts(model, te, device, H)
        summ = summarize(rows).assign(method=method.upper(), seed=seed)
        summ.to_csv(path, index=False)
        summaries.append(summ)

# ------------------------------------------------------------------ comparison table
base = pd.concat(summaries, ignore_index=True)
ours = []
for prefix in args.models:
    for s in (1, 2, 3):
        p = Path("outputs/horizons") / f"{prefix}_s{s}_{args.split}_summary.csv"
        if p.exists():
            d = pd.read_csv(p)
            ours.append(d.rename(columns={"CRPS_model": "CRPS", "MAE_model": "MAE", "cover90_model": "cover90"})
                        [["outcome", "h", "forecasts", "CRPS", "MAE", "cover90"]].assign(method=prefix, seed=s))
            if prefix == args.models[0]:
                ours.append(d.rename(columns={"CRPS_LOCFprob": "CRPS", "MAE_LOCF": "MAE",
                                              "cover90_LOCFprob": "cover90"})
                            [["outcome", "h", "forecasts", "CRPS", "MAE", "cover90"]].assign(method="LOCF", seed=s))
        else:
            log(f"(missing {p}: run scripts/horizons.py --names {prefix}_s1 {prefix}_s2 {prefix}_s3)")
allm = pd.concat([base] + ours, ignore_index=True)
allm = allm[allm["h"].isin(H)]

# same forecasts for every method?
counts = allm.groupby(["outcome", "h", "method"])["forecasts"].first().unstack("method")
same = counts.nunique(axis=1) == 1
log("\nSame forecasts for every method: " + ("YES" if same.all() else "NO -- see below"))
if not same.all():
    log(counts[~same].to_string())

order = [m for m in ["LOCF", "LMM", "GBM", "GRU"] + args.models if m in set(allm["method"])]
g = allm.groupby(["outcome", "h", "method"])
mean, sd = g[["CRPS", "MAE", "cover90"]].mean(), g[["CRPS"]].std()
idx = pd.MultiIndex.from_product([OUT, list(H)], names=["outcome", "h"])
for metric, fmt in [("CRPS", "{:.3f}"), ("MAE", "{:.3f}"), ("cover90", "{:.2f}")]:
    m = mean[metric].unstack("method").reindex(idx)[order]
    if metric == "CRPS":
        s = sd["CRPS"].unstack("method").reindex(idx)[order].fillna(0)
        cell = m.map(fmt.format) + " (" + s.map("{:.3f}".format) + ")"
        best = m.drop(columns="LOCF", errors="ignore").idxmin(axis=1)
        log(f"\n=== {args.split} | CRPS, mean (sd over seeds); lower is better. Best non-LOCF method per row: last column")
        log(cell.assign(best=best).to_string())
        gain = (1 - m.div(m["LOCF"], axis=0)) * 100
        log("\nCRPS reduction vs probabilistic LOCF (%):")
        log(gain.drop(columns="LOCF").round(1).to_string())
    else:
        log(f"\n=== {args.split} | {metric} (mean over seeds)")
        log(m.map(fmt.format).to_string())
mean.reset_index().to_csv(out_dir / f"comparison_{args.split}.csv", index=False)
log(f"\nSaved outputs/baselines/comparison_{args.split}.csv")
