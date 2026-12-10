"""Step 3: build the two semi-synthetic datasets (D44).

  uv run python scripts/make_synthetic.py
Writes data/synthetic_links/ (planted: cognition -> function 0.35, cognition -> behavior 0.12 per SD per year;
nothing else) and data/synthetic_null/ (no cross-domain links), each with train/val/test.npz, meta.json, truth.json.
"""
import json
import shutil
from pathlib import Path

import numpy as np

from alzheimers_trajectory_mapping.synthetic import NULL, PLANTED, make_semisynthetic

src = Path("data/processed")
meta = json.loads((src / "meta.json").read_text())
splits = {s: dict(np.load(src / f"{s}.npz", allow_pickle=True)) for s in ("train", "val", "test")}
for name, links in [("links", PLANTED), ("null", NULL)]:
    out = Path(f"data/synthetic_{name}")
    out.mkdir(parents=True, exist_ok=True)
    new = make_semisynthetic(splits, meta, links, seed=7)
    for s, arr in new.items():
        np.savez_compressed(out / f"{s}.npz", **arr)
    shutil.copy(src / "meta.json", out / "meta.json")
    (out / "truth.json").write_text(json.dumps({f"{t}<-{s}": w for (t, s), w in links.items()}, indent=1))
    y = new["val"]["Y"][new["val"]["MU"] > 0]
    print(f"{out}: written; planted links {dict((f'{s}->{t}', w) for (t, s), w in links.items()) or 'none'}")
for k, name in enumerate(meta["outcomes"]):
    real = splits["train"]["Y"][..., k][splits["train"]["MU"][..., k] > 0]
    synth = new["train"]["Y"][..., k][new["train"]["MU"][..., k] > 0]
    print(f"  {name:11s} real mean {real.mean():5.2f} sd {real.std():5.2f} at-floor {100 * (real == 0).mean():4.1f}% | "
          f"synthetic mean {synth.mean():5.2f} sd {synth.std():5.2f} at-floor {100 * (synth == 0).mean():4.1f}%")
