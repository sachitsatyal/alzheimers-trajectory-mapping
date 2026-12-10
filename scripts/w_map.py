"""Phase 2: read the learned coupling W (the model's own ABC map) from trained runs.

  uv run python scripts/w_map.py --names P2_sep_s1 P2_sep_s2 P2_sep_s3

For each run and subtype: Frobenius norm of W_{D<-D'}(c) (how strongly domain D' pushes the
change of domain D in the dynamics; 0 = no link). Printed per run, then mean and sd across
runs (subtypes matched by name via outputs/consensus_val.csv is a later step; here subtypes
are listed by index). Also prints which input columns fed each domain stream.
"""
import argparse

import pandas as pd

from alzheimers_trajectory_mapping.evaluate import load_run

parser = argparse.ArgumentParser()
parser.add_argument("--names", nargs="+", required=True)
args = parser.parse_args()
pd.set_option("display.width", 200)

rows = []
for i, name in enumerate(args.names):
    model, cfg, meta, _ = load_run(f"outputs/runs/{name}")
    if i == 0 and getattr(model, "encoder_mode", "shared") == "domain_separated":
        for D, cols in model.encoder.columns.items():
            print(f"{D} stream inputs ({len(cols)}): {cols}")
        print("unused ABC-history inputs:", model.encoder.unassigned, "\n")
    for c, links in model.dynamics.interaction_map().items():
        for link, value in links.items():
            rows.append({"run": name, "subtype": c, "link": link, "W_norm": value})
df = pd.DataFrame(rows)
order = ["A<-B", "A<-C", "B<-A", "B<-C", "C<-A", "C<-B"]
per_run = df.pivot_table(index=["run", "subtype"], columns="link", values="W_norm")[order]
print("=== W norm per run and subtype\n", per_run.round(3).to_string(), "\n")
overall = df.groupby(["run", "link"])["W_norm"].mean().unstack()[order]   # average over subtypes
print("=== W norm averaged over subtypes: mean and sd across runs")
print(pd.DataFrame({"mean": overall.mean(), "sd": overall.std()}).T.round(3).to_string())
