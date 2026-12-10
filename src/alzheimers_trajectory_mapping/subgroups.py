"""Step 4 of the paper plan: forecast accuracy by subgroup (sex, Hispanic ethnicity, baseline diagnosis).

Rows are per-forecast scores (patient, outcome, h, crps of the model, crps of probabilistic LOCF, coverage),
averaged over seeds. For every subgroup and outcome: CRPS, CRPS reduction vs probabilistic LOCF with a 95%
bootstrap interval over patients (all of a patient's forecasts resampled together), and 90% coverage.
Pre-specified flag (D48): a subgroup is flagged if its CRPS reduction is below half of the overall reduction for that
outcome, or its 90% coverage is outside 0.85-0.97.
"""

import numpy as np
import pandas as pd


def static_group(S: np.ndarray, meta: dict, column: str, labels: dict) -> np.ndarray:
    """Map a static covariate (S stores 1-based level indices, 0 = missing) to labels {raw value: label}."""
    j = meta["static_columns"].index(column)
    levels = meta["static_levels"][column]
    raw = np.array([levels[i - 1] if i > 0 else np.nan for i in S[:, j]])
    return np.array([labels.get(v, "unknown") if not np.isnan(v) else "unknown" for v in raw], dtype=object)


def bootstrap_gain(rows: pd.DataFrame, n_boot=1000, seed=0):
    """CRPS reduction vs baseline (%), with a 95% interval from resampling patients."""
    pid = pd.factorize(rows["patient"])[0]
    P = pid.max() + 1
    m = np.bincount(pid, rows["crps"].to_numpy(), P)
    b = np.bincount(pid, rows["base_crps"].to_numpy(), P)
    gain = 100 * (1 - m.sum() / b.sum())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, P, (n_boot, P))
    boot = 100 * (1 - m[draws].sum(1) / b[draws].sum(1))
    return gain, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def subgroup_table(rows: pd.DataFrame, group_cols: list, n_boot=1000, min_patients=20) -> pd.DataFrame:
    """rows: patient, outcome, crps, base_crps, covered + one column per grouping. One row per group x outcome."""
    out = []
    for outcome, sub in rows.groupby("outcome"):
        overall = 100 * (1 - sub["crps"].sum() / sub["base_crps"].sum())
        out.append(_row("all", "all", outcome, sub, n_boot, overall))
        for col in group_cols:
            for level, g in sub.groupby(col):
                if level == "unknown" or g["patient"].nunique() < min_patients:
                    continue
                out.append(_row(col, level, outcome, g, n_boot, overall))
    t = pd.DataFrame(out)
    t["flag"] = (t["gain_%"] < 0.5 * t["overall_gain_%"]) | (t["cover90"] < 0.85) | (t["cover90"] > 0.97)
    return t


def _row(col, level, outcome, g, n_boot, overall):
    gain, lo, hi = bootstrap_gain(g, n_boot)
    return {"grouping": col, "group": level, "outcome": outcome, "patients": g["patient"].nunique(),
            "forecasts": len(g), "CRPS": g["crps"].mean(), "CRPS_LOCFprob": g["base_crps"].mean(),
            "gain_%": gain, "gain_lo": lo, "gain_hi": hi, "overall_gain_%": overall, "cover90": g["covered"].mean()}
