"""Cognition -> behavior, tested the way the literature tests it (pre-specified in D27).

Why: total NPI-Q severity mixes symptoms that move in different directions as dementia
progresses (apathy, psychosis and agitation tend to rise; depression and anxiety often do
not), and our one-year, beyond-own-history tests found only a weak cognition -> behavior
link. Here the 12 NPI-Q items are grouped into the four EADC-NPI factors (Aalten et al.
2007) and the link is tested with four classical designs:

  1. levels      group severity at a visit ~ worse cognition now (+ age; adjusted: + function)
                 -> "patients with worse cognition carry more symptoms" (between-person)
  2. change      group severity change to the next visit (lag 1, 2, 3 visits) ~ cognition,
                 function, own level, age, diagnosis, gap (+ history covariates)
  3. onset       symptom absent at t -> present at t+1 (discrete-time hazard, pooled
                 logistic regression) ~ cognition level (+ recent cognitive decline)
  4. slopes      each patient's behavior slope ~ their MMSE slope (two-stage parallel
                 process, patients with >= 3 visits)

The item severities are not model inputs (they are summarized in NPIQ_SEV / NPIQ_COUNT),
so they are read from the raw TARCC file and aligned to the tensor positions (visit rank
within patient, the same order `transforms.clean` uses).
"""

import numpy as np
import pandas as pd
from scipy import stats

from .cross_lagged import cluster_ols as _cluster_ols
from .outcomes import NPI_INFORMANT, NPI_SYMPTOMS, VALID_INFORMANT

# EADC-NPI four-factor structure (Aalten et al., 2007).
GROUPS = {
    "PSYCHOSIS": ["DEL", "HALL", "NITE"],
    "HYPERACTIVITY": ["AGIT", "ELAT", "DISN", "IRR", "MOT"],
    "AFFECTIVE": ["DEPD", "ANX"],
    "APATHY": ["APA", "APP"],
}
# Pre-specified expectation (D27): cognition -> psychosis, hyperactivity and apathy;
# affective symptoms are the comparison group (literature: weak or no link with cognition).
EXPECTED_LINK = {"PSYCHOSIS": True, "HYPERACTIVITY": True, "APATHY": True, "AFFECTIVE": False}


def item_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Per visit and NPI-Q symptom: 0 if absent, 1-3 if present, NaN if not validly
    observed (form not done, item unknown, or 'yes' without a valid severity).
    Same validity rules as outcomes.npiq, applied per item."""
    form_done = df[NPI_INFORMANT].isin(VALID_INFORMANT)
    out = {}
    for s in NPI_SYMPTOMS:
        present = pd.to_numeric(df[f"B5_{s}"], errors="coerce")
        sev = pd.to_numeric(df[f"B5_{s}SEV"], errors="coerce")
        value = np.where(present == 0, 0.0, np.where((present == 1) & sev.isin([1, 2, 3]), sev, np.nan))
        out[s] = np.where(form_done, value, np.nan)
    return pd.DataFrame(out, index=df.index)


def group_severity(items: pd.DataFrame, groups: dict = None) -> pd.DataFrame:
    """Sum of item severities per group; NaN unless every item of the group is observed."""
    groups = groups or GROUPS
    return pd.DataFrame({g: items[s].sum(axis=1, min_count=len(s)).where(items[s].notna().all(axis=1))
                         for g, s in groups.items()}, index=items.index)


def visit_table(raw: pd.DataFrame, patient_column="PATID", visit_column="VISIT") -> pd.DataFrame:
    """Raw visits -> PATID, t (rank of the visit within the patient, as in the tensors),
    the 12 item severities, the four group severities and their sum (ALL12 = NPIQ_SEV)."""
    raw = raw.rename(columns=str.upper)
    items = item_severity(raw)
    table = pd.concat([raw[[patient_column.upper(), visit_column.upper()]].rename(
        columns={patient_column.upper(): "PATID", visit_column.upper(): "VISIT"}), items,
        group_severity(items)], axis=1)
    table["ALL12"] = items.sum(axis=1, min_count=len(NPI_SYMPTOMS))
    table["INFORMANT"] = pd.to_numeric(raw[NPI_INFORMANT], errors="coerce").where(
        raw[NPI_INFORMANT].isin(VALID_INFORMANT)).to_numpy()
    table = table.sort_values(["PATID", "VISIT"]).reset_index(drop=True)
    table["t"] = table.groupby("PATID").cumcount()
    return table


def align(table: pd.DataFrame, arrays: dict, columns: list) -> dict:
    """{column: (N, T) array} on the split's tensor grid (NaN where unobserved)."""
    N, T = arrays["PI"].shape
    row_of = {p: i for i, p in enumerate(np.asarray(arrays["PATID"]))}
    sub = table[table["PATID"].isin(row_of)]
    r, t = sub["PATID"].map(row_of).to_numpy(), sub["t"].to_numpy()
    out = {}
    for c in columns:
        a = np.full((N, T), np.nan)
        a[r, t] = sub[c].to_numpy(float)
        out[c] = a
    return out


def alignment_check(grid: dict, arrays: dict, meta: dict) -> dict:
    """Agreement between ALL12 from the raw items and NPIQ_SEV in the tensors."""
    k = list(meta["outcomes"]).index("NPIQ_SEV")
    model_sev = np.where(arrays["MU"][..., k] > 0, arrays["Y"][..., k] + meta["outcomes"]["NPIQ_SEV"]["low"], np.nan)
    both = ~np.isnan(model_sev) & ~np.isnan(grid["ALL12"])
    return {"visits_compared": int(both.sum()),
            "agree": float((model_sev[both] == grid["ALL12"][both]).mean()) if both.any() else float("nan")}


def add_groups(pairs: pd.DataFrame, grid: dict, names: list, lag: int = 1,
               min_gap=0.5, max_gap=2.0) -> pd.DataFrame:
    """Adds <G>_now, <G>_change (t -> t+lag), <G>_prev_slope (t-1 -> t, per year) and
    <G>_onset (1 if absent at t and present at t+lag, 0 if absent at both, NaN otherwise)."""
    pairs = pairs.copy()
    r, t = pairs["row"].to_numpy(), pairs["t"].to_numpy()
    tp = np.maximum(t - 1, 0)
    prev_ok = (t >= 1) & (pairs["prev_gap"].to_numpy(float) >= min_gap) & (pairs["prev_gap"].to_numpy(float) <= max_gap)
    for g in names:
        now, nxt, prv = grid[g][r, t], grid[g][r, t + lag], np.where(prev_ok, grid[g][r, tp], np.nan)
        pairs[f"{g}_now"] = now
        pairs[f"{g}_change"] = nxt - now
        pairs[f"{g}_prev_slope"] = (now - prv) / pairs["prev_gap"].to_numpy(float)
        pairs[f"{g}_onset"] = np.where((now == 0) & ~np.isnan(nxt), (nxt > 0).astype(float), np.nan)
    return pairs


def _z(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / (x.std() or 1.0)


def cluster_logit(y: np.ndarray, X: np.ndarray, groups: np.ndarray, iters: int = 50) -> tuple:
    """Logistic regression (Newton) with cluster-robust (CR1) standard errors."""
    n, p = X.shape
    beta = np.zeros(p)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H + 1e-8 * np.eye(p), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    mu = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
    bread = np.linalg.pinv(X.T @ (X * (mu * (1 - mu))[:, None]))
    _, g_idx = np.unique(groups, return_inverse=True)
    G = g_idx.max() + 1
    scores = np.zeros((G, p))
    np.add.at(scores, g_idx, X * (y - mu)[:, None])
    V = (G / (G - 1)) * ((n - 1) / (n - p)) * bread @ (scores.T @ scores) @ bread
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    pval = 2 * stats.norm.sf(np.abs(beta / np.where(se > 0, se, np.nan)))
    return beta, se, pval, G


def _design(d: pd.DataFrame, terms: dict) -> tuple:
    """terms: {name: column}; z-scored predictors + age/10y, gap, diagnosis dummies."""
    parts = {"intercept": np.ones(len(d))}
    for name, col in terms.items():
        parts[name] = _z(d[col]).to_numpy()
    if "age" in d:
        parts["age_per10y"] = ((d["age"] - 70.0) / 10.0).to_numpy()
    if "gap" in d and d["gap"].nunique() > 1:
        parts["gap_years"] = (d["gap"] - d["gap"].mean()).to_numpy()
    if "dx" in d:
        for level in ("MCI/other", "dementia"):
            if (d["dx"] == level).any() and d["dx"].nunique() > 1:
                parts[f"dx_{level}"] = (d["dx"] == level).astype(float).to_numpy()
    return np.column_stack(list(parts.values())), list(parts)


def _rows(beta, se, p, G, names, keep, n, extra: dict, odds=False):
    out = []
    for j, name in enumerate(names):
        if name not in keep:
            continue
        row = {**extra, "term": name, "coef": beta[j], "se": se[j], "p": p[j], "n": n, "patients": G}
        if odds:
            row.update(OR=np.exp(beta[j]), OR_low=np.exp(beta[j] - 1.96 * se[j]), OR_high=np.exp(beta[j] + 1.96 * se[j]))
        out.append(row)
    return out


def level_association(pairs: pd.DataFrame, outcome: str, adjust_function: bool = False) -> list:
    """Symptom level at t ~ worse cognition at t (z) + age [+ function]. One row per pair-start
    visit; patient-clustered SEs. Coefficient = symptom points per 1 SD worse cognition."""
    terms = {"cognition": "cognition_comp_now"}
    if adjust_function:
        terms["function"] = "function_comp_now"
    d = pairs.dropna(subset=[f"{outcome}_now", "age", *terms.values()]).drop_duplicates(["PATID", "t"])
    d = d.drop(columns=["gap", "dx"], errors="ignore")
    X, names = _design(d, terms)
    beta, se, p, G = _cluster_ols(d[f"{outcome}_now"].to_numpy(float), X, d["PATID"].to_numpy())
    return _rows(beta, se, p, G, names, list(terms), len(d),
                 {"analysis": "levels" + ("+function" if adjust_function else ""), "outcome": outcome})


def change_model(pairs: pd.DataFrame, outcome: str, history: list = None, extra: list = None,
                 label: str = "") -> list:
    """Change in symptom group to t+lag ~ cognition, function (levels, z) + own level + age
    + diagnosis + gap [+ history covariates incl. the group's own previous slope]."""
    terms = {"cognition": "cognition_comp_now", "function": "function_comp_now", "own_level": f"{outcome}_now"}
    if history:
        terms.update({f"x_{c}": c for c in history + [f"{outcome}_prev_slope"]})
    terms.update({f"x_{c}": c for c in (extra or [])})
    d = pairs.dropna(subset=[f"{outcome}_change", "age", "gap", *terms.values()])
    d = d.loc[:, d.nunique() > 1] if len(d) else d
    terms = {k: v for k, v in terms.items() if v in d}
    if len(d) < 30 or "cognition_comp_now" not in d:
        return []
    X, names = _design(d, terms)
    beta, se, p, G = _cluster_ols(d[f"{outcome}_change"].to_numpy(float), X, d["PATID"].to_numpy())
    lag = int(pairs["lag"].iloc[0]) if "lag" in pairs else 1
    return _rows(beta, se, p, G, names, ["cognition", "function"], len(d),
                 {"analysis": f"change_lag{lag}" + ("+history" if history else "") + label, "outcome": outcome,
                  "dep_sd": d[f"{outcome}_change"].std()})


def onset_model(pairs: pd.DataFrame, outcome: str, decline: bool = False, extra: list = None,
                label: str = "") -> list:
    """New symptoms: among pairs with the group absent at t, P(present at t+1) ~ cognition,
    function (z) + age + diagnosis + gap [+ recent MMSE and neuropsych decline].
    Odds ratios per 1 SD worse."""
    terms = {"cognition": "cognition_comp_now", "function": "function_comp_now"}
    if decline:
        terms.update({"cognitive_decline_MMSE": "MMSE_prev_slope", "cognitive_decline_NEURO": "NEURO_prev_slope"})
    terms.update({f"x_{c}": c for c in (extra or [])})
    d = pairs.dropna(subset=[f"{outcome}_onset", "age", "gap", *terms.values()])
    if len(d) < 30 or d[f"{outcome}_onset"].sum() < 10:
        return []
    terms = {k: v for k, v in terms.items() if k in ("cognition", "function") or d[v].nunique() > 1}
    X, names = _design(d, terms)
    beta, se, p, G = cluster_logit(d[f"{outcome}_onset"].to_numpy(float), X, d["PATID"].to_numpy())
    keep = [k for k in terms if not k.startswith("x_")]
    return _rows(beta, se, p, G, names, keep, len(d),
                 {"analysis": "onset" + ("+decline" if decline else "") + label, "outcome": outcome,
                  "events": int(d[f"{outcome}_onset"].sum())}, odds=True)


def patient_slopes(grid: dict, arrays: dict, meta: dict, names: list, min_visits: int = 3) -> pd.DataFrame:
    """Per patient: least-squares slope (points/year) of worse MMSE (negated) and of each
    behavior group, using observed visits only; baseline levels and age at the first visit."""
    k = list(meta["outcomes"]).index("MMSE")
    mmse = np.where(arrays["MU"][..., k] > 0, -(arrays["Y"][..., k] + meta["outcomes"]["MMSE"]["low"]), np.nan)
    t_abs = arrays["tau"][..., 0]
    i_age = meta["feature_columns"].index("AGE")
    st = meta["standardizer"]
    rows = []
    for i, pid in enumerate(np.asarray(arrays["PATID"])):
        alive = arrays["PI"][i] > 0
        row = {"PATID": pid, "age": arrays["X"][i, 0, i_age] * st["std"]["AGE"] + st["mean"]["AGE"]}
        for name, series in [("MMSE", mmse[i])] + [(g, grid[g][i]) for g in names]:
            ok = alive & ~np.isnan(series)
            if ok.sum() >= min_visits and np.ptp(t_abs[i, ok]) > 0:
                row[f"{name}_slope"] = np.polyfit(t_abs[i, ok], series[ok], 1)[0]
                row[f"{name}_base"] = series[ok][0]
        rows.append(row)
    return pd.DataFrame(rows)


def slope_model(slopes: pd.DataFrame, outcome: str) -> list:
    """Behavior slope ~ cognitive (MMSE) decline slope + both baselines + age. One row per
    patient (ordinary SEs via the cluster formula with one cluster per patient)."""
    terms = {"cognitive_slope": "MMSE_slope", "cognition_base": "MMSE_base", "own_base": f"{outcome}_base"}
    d = slopes.dropna(subset=[f"{outcome}_slope", "age", *terms.values()])
    if len(d) < 30:
        return []
    X, names = _design(d, terms)
    beta, se, p, G = _cluster_ols(d[f"{outcome}_slope"].to_numpy(float), X, d["PATID"].to_numpy())
    r = stats.spearmanr(d["MMSE_slope"], d[f"{outcome}_slope"])
    return _rows(beta, se, p, G, names, ["cognitive_slope"], len(d),
                 {"analysis": "slopes", "outcome": outcome, "spearman": r.statistic})
