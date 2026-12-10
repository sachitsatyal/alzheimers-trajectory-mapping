"""Train one configuration with several seeds and summarize (mean and sd).

  uv run python scripts/seeds.py --name kl001 --seeds 1 2 3
  uv run python scripts/seeds.py --name noanchor --set model.decoder_anchor=false
Runs go to outputs/runs/<name>_s<seed>; the summary to outputs/runs/<name>_seeds_summary.csv.
The data split is fixed by preprocessing; the seed changes initialization and batch order.
"""
import argparse

import pandas as pd
import torch
import yaml

from alzheimers_trajectory_mapping.evaluate import evaluate_run
from alzheimers_trajectory_mapping.train import load_config, train

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
parser.add_argument("--set", nargs="*", default=[])
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--allow-cpu", action="store_true", help="train even if no CUDA GPU is visible (very slow)")
parser.add_argument("--quiet", action="store_true", help="no per-epoch lines")
args = parser.parse_args()

# Stop early instead of silently training on the CPU (MH_s1, 9 Nov: 370 s/epoch on CPU vs ~9 s on the GPU).
print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | GPU visible: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)
if not torch.cuda.is_available():
    if not args.allow_cpu:
        raise SystemExit("No CUDA GPU visible to PyTorch -> stopping. Fix the GPU (see PROJECT_LOG lessons) "
                         "or pass --allow-cpu.")
    torch.set_num_threads(4)   # keep the workstation responsive
device = "cuda" if torch.cuda.is_available() else "cpu"

overrides = {k: yaml.safe_load(v) for k, v in (item.split("=", 1) for item in args.set)}
tables = []
for seed in args.seeds:
    run = f"outputs/runs/{args.name}_s{seed}"
    cfg = load_config(args.config, {**overrides, "training.seed": seed})
    print(f"=== {run} (seed {seed}) on {device}", flush=True)
    train(cfg, run, device=device, verbose=not args.quiet)
    table = evaluate_run(run)
    tables.append(table)
    print(f"seed {seed}: CRPS", table["model_CRPS"].round(3).to_dict(), flush=True)

metrics = ["model_CRPS", "model_MAE", "model_NLL", "model_cover90"]
summary = pd.concat(tables).groupby(level=0)[metrics].agg(["mean", "std"]).round(3)
pd.set_option("display.width", 200)
print(summary.to_string())
summary.to_csv(f"outputs/runs/{args.name}_seeds_summary.csv")