"""One pre-specified table for all six ABC links (PROJECT_LOG D36).

The cognition <-> behavior pair received targeted checks (D27-D31); this module applies the
checks that transfer to every directed link, so all six are judged by one rule:

  statistics   cross-lagged regression, composite levels (function = IADL + PSMS, behavior =
               NPI-Q severity, cognition = MMSE + neuropsych), controls for the other domains,
               own level, age, diagnosis, gap; primary = 1 visit ahead + history covariates,
               secondary = 2 visits ahead. Standardized = coefficient / SD of the outcome change.
  sensitivity  same NPI-Q informant at both visits; + anti-dementia medication, depression
               diagnosis, psychiatric history.
  model        multi-horizon model (MH) scramble test per horizon (outputs/horizons/*_scramble.csv).

Primary outcome per target domain: function = IADL, behavior = NPI-Q severity, cognition = MMSE
(PSMS and NPI-Q count reported alongside).
"""

import numpy as np
import pandas as pd

from .cross_lagged import SPECS, fit_outcome, predictor_scale

LETTER = {"function": "A", "behavior": "B", "cognition": "C"}
TARGETS = {"function": ["IADL", "PSMS"], "behavior": ["NPIQ_SEV", "NPIQ_COUNT"], "cognition": ["MMSE"]}
PRIMARY = {"function": "IADL", "behavior": "NPIQ_SEV", "cognition": "MMSE"}
LINKS = [(s, t) for s in ("cognition", "function", "behavior") for t in ("function", "behavior", "cognition") if s != t]
N_TESTS = 12                        # 6 links x 2 horizons (primary outcome) -> Bonferroni
ALPHA_TRAIN = 0.05 / N_TESTS


def dep_sd(pairs: pd.DataFrame, outcome: str, predictors: dict, extra: list) -> float:
    need = list(predictors.values()) + [f"{outcome}_change", f"{outcome}_now", "age", "gap"] + list(extra)
    return pairs.dropna(subset=list(dict.fromkeys(need)))[f"{outcome}_change"].std()


def link_estimates(pairs: pd.DataFrame, extra: list = None, scale: dict = None, label: str = "") -> pd.DataFrame:
    """Every directed cross-domain link on every target outcome: coefficient (per 1 SD worse
    source level), standardized coefficient, p, pairs, patients."""
    predictors = SPECS["composite"]
    extra = list(extra or [])
    scale = scale or predictor_scale(pairs, predictors)
    rows = []
    for target, outcomes in TARGETS.items():
        for outcome in outcomes:
            tab, n, G = fit_outcome(pairs, outcome, scale, predictors, extra=extra)
            if tab is None:
                continue
            sd = dep_sd(pairs, outcome, predictors, extra)
            for _, r in tab[(tab["part"] == "level") & (tab["predictor"] != target)].iterrows():
                rows.append({"analysis": label, "source": r["predictor"], "target": target, "outcome": outcome,
                             "primary": outcome == PRIMARY[target], "coef": r["coef"], "std": r["coef"] / sd,
                             "p": r["p"], "pairs": n, "patients": G})
    return pd.DataFrame(rows)


def model_links(scramble: pd.DataFrame) -> pd.DataFrame:
    """MH scramble long table -> per (source, outcome, h): mean and sd over runs of % and points,
    and whether mean > 2 sd."""
    inv = {v: k for k, v in LETTER.items()}
    per_run = scramble.groupby(["run", "history", "outcome", "h"])[["pct", "abs_change"]].mean().reset_index()
    g = per_run.groupby(["history", "outcome", "h"])
    out = g.mean(numeric_only=True).join(g.std(numeric_only=True), rsuffix="_sd").reset_index()
    out["source"] = out["history"].map(inv)
    out["signal"] = out["pct"] > 2 * out["pct_sd"]
    return out


def verdicts(train: pd.DataFrame, val: pd.DataFrame, sens: pd.DataFrame, model: pd.DataFrame = None) -> pd.DataFrame:
    """Pre-specified rule (D36), primary outcome per link.
    stats:  train p < 0.05/12 and val same sign with p < 0.05, at 1 visit (+history) or 2 visits.
    model:  MH scramble > 2 sd at >= 2 of 3 horizons.
    robust_to_checks: train estimate keeps sign and >= 50% of size with same informant and
            with medication/psychiatric adjustment (primary analysis).
    Robust = stats and model and checks; Supported = (stats or model) and checks;
    Weak = train p < 0.05 in any analysis or model > 2 sd at one horizon; None otherwise."""
    rows = []
    for s, t in LINKS:
        o = PRIMARY[t]
        sel = lambda d, a: d[(d.source == s) & (d.outcome == o) & (d.analysis == a)]
        stats_ok, any_train = False, False
        for a in ("lag1+history", "lag2"):
            tr, va = sel(train, a), sel(val, a)
            if len(tr) and len(va):
                tr, va = tr.iloc[0], va.iloc[0]
                any_train |= tr.p < 0.05
                stats_ok |= (tr.p < ALPHA_TRAIN) and (np.sign(va.coef) == np.sign(tr.coef)) and (va.p < 0.05)
        base = sel(train, "lag1+history")
        checks_ok = False
        if len(base):
            b = base.iloc[0].coef
            ok = []
            for a in ("lag1+history|same_informant", "lag1+history|meds"):
                x = sel(sens, a)
                ok.append(len(x) > 0 and np.sign(x.iloc[0].coef) == np.sign(b) and abs(x.iloc[0].coef) >= 0.5 * abs(b))
            checks_ok = all(ok)
        n_signal = 0
        if model is not None and len(model):
            m = model[(model.source == s) & (model.outcome == o)]
            n_signal = int(m["signal"].sum())
        model_ok = n_signal >= 2
        if stats_ok and model_ok and checks_ok:
            verdict = "Robust"
        elif (stats_ok or model_ok) and checks_ok:
            verdict = "Supported"
        elif any_train or n_signal >= 1 or stats_ok or model_ok:
            verdict = "Weak"
        else:
            verdict = "None"
        rows.append({"link": f"{s} -> {t}", "outcome": o, "stats_rule": stats_ok, "model_horizons": n_signal,
                     "checks_hold": checks_ok, "verdict": verdict})
    return pd.DataFrame(rows)
