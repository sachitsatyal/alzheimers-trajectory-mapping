"""Strengthening the cognition -> behavior result (pre-specified in PROJECT_LOG D29).

  direction     reverse models: does each behavior group predict later cognitive (MMSE)
                decline, and conversion to dementia? Compared with the forward models on a
                common scale (coefficient / SD of the outcome's change).
  sensitivity   forward models re-fitted (a) with medication and psychiatric covariates,
                (b) on pairs where the same informant answered the NPI-Q at both visits,
                (c) within each baseline diagnosis.
  onset curves  MMSE around the visit a symptom group first appears, versus matched
                patients who never develop it (same baseline diagnosis, same visit number).
"""

import re

import numpy as np
import pandas as pd
from scipy import stats

from .behavior_groups import _cluster_ols, _design, _rows, cluster_logit

# Psychotropic classes matched in the prescription name fields (generic and brand names).
DRUG_CLASSES = {
    "ANTIPSYCHOTIC": r"quetiapine|seroquel|risperid|olanzapin|zyprexa|aripipra|abilify|haloperid|haldol|ziprasid|"
                     r"geodon|clozap|clozaril|lurasid|latuda|brexpip|rexulti|pimavanserin|nuplazid",
    "ANTIDEPRESSANT": r"sertral|zoloft|citalopram|celexa|lexapro|fluoxet|prozac|paroxet|paxil|bupropion|wellbutrin|"
                      r"mirtazap|remeron|trazod|desyrel|venlafax|effexor|duloxet|cymbalta|amitript|elavil|"
                      r"nortript|pamelor|desvenlafax|pristiq|vortiox|trintellix|vilazod",
    "ANXIOLYTIC_HYPNOTIC": r"lorazepam|ativan|alprazol|xanax|clonazep|klonopin|diazep|valium|temazep|restoril|"
                           r"zolpidem|ambien|eszopic|lunesta|buspir|buspar",
    "ANTIDEMENTIA_NAME": r"donepez|aricept|rivastig|exelon|galantam|razadyne|memantin|namenda|namzaric",
}


def medication_flags(raw: pd.DataFrame, name_columns: list) -> pd.DataFrame:
    """1 if any recorded prescription name at the visit matches the class, else 0; NaN if no
    name was recorded at all (TARCC records at most a few names per visit -> partial capture)."""
    names = raw[name_columns].astype(str).apply(lambda s: s.str.lower().where(raw[s.name].notna(), ""))
    joined = names.agg(" ".join, axis=1)
    any_name = names.apply(lambda s: s.str.strip().ne("") & s.ne("nan")).any(axis=1)
    out = {c: np.where(any_name, joined.str.contains(rx, regex=True).astype(float), np.nan)
           for c, rx in DRUG_CLASSES.items()}
    return pd.DataFrame(out, index=raw.index)


def feature_raw(arrays: dict, meta: dict, name: str):
    """Unstandardized input column (N, T) with NaN where masked; None if not an input."""
    cols = [c.upper() for c in meta["feature_columns"]]
    if name.upper() not in cols:
        return None
    i = cols.index(name.upper())
    col = meta["feature_columns"][i]
    st = meta["standardizer"]
    v = arrays["X"][..., i] * st["std"].get(col, 1.0) + st["mean"].get(col, 0.0)
    return np.where(arrays["M"][..., i] > 0, v, np.nan)


def add_now_next(pairs: pd.DataFrame, grid: np.ndarray, name: str, lag: int = 1) -> pd.DataFrame:
    """<name>_now and <name>_next from an (N, T) grid at the pair positions."""
    pairs = pairs.copy()
    r, t = pairs["row"].to_numpy(), pairs["t"].to_numpy()
    pairs[f"{name}_now"], pairs[f"{name}_next"] = grid[r, t], grid[r, t + lag]
    return pairs


def reverse_model(pairs: pd.DataFrame, group: str, history: list = None) -> list:
    """MMSE change (worse = +) to t+lag ~ behavior group level (z) + cognition + function
    + own MMSE level + age + diagnosis + gap [+ history incl. the group's previous slope]."""
    terms = {"behavior": f"{group}_now", "cognition": "cognition_comp_now", "function": "function_comp_now",
             "own_level": "MMSE_now"}
    if history:
        terms.update({f"x_{c}": c for c in history + [f"{group}_prev_slope"]})
    d = pairs.dropna(subset=["MMSE_change", "age", "gap", *terms.values()])
    if len(d) < 30:
        return []
    X, names = _design(d, terms)
    beta, se, p, G = _cluster_ols(d["MMSE_change"].to_numpy(float), X, d["PATID"].to_numpy())
    lag = int(pairs["lag"].iloc[0]) if "lag" in pairs else 1
    return _rows(beta, se, p, G, names, ["behavior"], len(d),
                 {"analysis": f"reverse_lag{lag}" + ("+history" if history else ""), "outcome": group,
                  "dep_sd": d["MMSE_change"].std()})


def conversion_model(pairs: pd.DataFrame, group: str) -> list:
    """Among visits without dementia, P(dementia at the next visit) ~ behavior group (z)
    + cognition + function + age + gap. Odds ratios per 1 SD worse."""
    terms = {"behavior": f"{group}_now", "cognition": "cognition_comp_now", "function": "function_comp_now"}
    d = pairs[(pairs["DEMENTED_now"] == 0)].dropna(subset=["DEMENTED_next", "age", "gap", *terms.values()])
    d = d.drop(columns=["dx"], errors="ignore")
    if len(d) < 30 or d["DEMENTED_next"].sum() < 10:
        return []
    X, names = _design(d, terms)
    y = (d["DEMENTED_next"] > 0.5).astype(float).to_numpy()
    beta, se, p, G = cluster_logit(y, X, d["PATID"].to_numpy())
    return _rows(beta, se, p, G, names, list(terms), len(d),
                 {"analysis": "conversion", "outcome": group, "events": int(y.sum())}, odds=True)


def onset_aligned(grid: np.ndarray, mmse: np.ndarray, alive: np.ndarray, patids, dx_of: dict,
                  before: int = 3, after: int = 2, seed: int = 0, controls: str = "risk_set") -> pd.DataFrame:
    """MMSE at visits relative to the first appearance of a symptom group.

    Case: group observed absent at >= 1 earlier visit, never present before, present at
    visit k. Control (same baseline diagnosis, aligned at its own visit k, drawn without
    replacement where possible):
      risk_set (default, D31): symptom-free at every observed visit up to and including k
               (observed at k, >= 1 earlier observed visit); later visits unrestricted, so a
               future case can serve as a control (incidence-density sampling).
      never    (D29 original): absent at every observed visit, ever. Conditions on the
               future -> selects patients who stay well and keep coming (biased; kept only
               for comparison).
    Returns long rows: PATID, pair, role (case/control), rel (visit - k), MMSE."""
    rng = np.random.default_rng(seed)
    N, T = grid.shape
    obs = alive & ~np.isnan(grid)
    present = obs & (grid > 0)
    first_present = np.where(present.any(1), present.argmax(1), T)
    first_obs = np.where(obs.any(1), obs.argmax(1), T)
    dx = lambda i: dx_of.get(patids[i], "unknown") if dx_of else "unknown"
    cases = [(i, first_present[i]) for i in range(N) if first_present[i] < T and first_obs[i] < first_present[i]]
    used, rows = set(), []
    for i, k in cases:
        if controls == "never":
            cand = [j for j in range(N) if j != i and dx(j) == dx(i) and not present[j].any()
                    and obs[j].sum() >= 2 and alive[j].sum() >= k + 1]
        else:
            cand = [j for j in range(N) if j != i and dx(j) == dx(i) and obs[j, k] and first_present[j] > k
                    and first_obs[j] < k]
        if not cand:
            continue
        fresh = [j for j in cand if j not in used]
        j = rng.choice(fresh or cand)
        used.add(j)
        for role, who in (("case", i), ("control", j)):
            for t in range(max(0, k - before), min(T, k + after + 1)):
                if alive[who, t] and not np.isnan(mmse[who, t]):
                    rows.append({"PATID": patids[who], "pair": patids[i], "role": role, "rel": t - k,
                                 "MMSE": mmse[who, t]})
    return pd.DataFrame(rows)


def onset_summary(long: pd.DataFrame) -> dict:
    """Case minus control: MMSE one visit before onset, and MMSE change over the two visits
    before onset (rel -2 -> -1) and into onset (-1 -> 0). Welch t-tests on patient values."""
    if long.empty:
        return {}
    w = long.pivot_table(index=["role", "pair"], columns="rel", values="MMSE")
    out = {"cases": int((long["role"] == "case").groupby(long["pair"]).any().sum())}
    def diff(series_fn, key):
        c, k = series_fn(w.loc["case"]).dropna(), series_fn(w.loc["control"]).dropna()
        if len(c) > 5 and len(k) > 5:
            out[key] = c.mean() - k.mean()
            out[key + "_p"] = stats.ttest_ind(c, k, equal_var=False).pvalue
            out[key + "_n"] = (len(c), len(k))
    if -1 in w.columns:
        diff(lambda x: x[-1], "level_before")
    if {-2, -1} <= set(w.columns):
        diff(lambda x: x[-1] - x[-2], "change_before")
    if {-1, 0} <= set(w.columns):
        diff(lambda x: x[0] - x[-1], "change_into_onset")
    return out
