"""D27: NPI-Q symptom groups, alignment to the tensors, onset coding, lagged pairs, logistic SEs."""
import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.behavior_groups import (GROUPS, add_groups, align, change_model, cluster_logit,
                                                           group_severity, item_severity, visit_table)
from alzheimers_trajectory_mapping.cross_lagged import visit_pairs
from alzheimers_trajectory_mapping.outcomes import NPI_SYMPTOMS


def _raw(rows):
    """rows: list of (PATID, VISIT, informant, {symptom: (present, severity)}); others absent."""
    out = []
    for pid, visit, inf, items in rows:
        r = {"PATID": pid, "VISIT": visit, "B5_NPIQINF": inf}
        for s in NPI_SYMPTOMS:
            present, sev = items.get(s, (0, 0))
            r[f"B5_{s}"], r[f"B5_{s}SEV"] = present, sev
        out.append(r)
    return pd.DataFrame(out)


def test_item_validity_rules_match_outcomes():
    raw = _raw([(1, 1, 1, {"DEL": (1, 2)}),          # valid yes, severity 2
                (1, 2, 0, {}),                       # form not done -> all NaN
                (1, 3, 2, {"HALL": (1, 0)}),         # yes without a valid severity -> NaN
                (1, 4, 3, {"APA": (9, 0)})])         # unknown -> NaN
    it = item_severity(raw)
    assert it.loc[0, "DEL"] == 2 and it.loc[0, "HALL"] == 0
    assert it.loc[1].isna().all()
    assert np.isnan(it.loc[2, "HALL"]) and it.loc[2, "DEL"] == 0
    assert np.isnan(it.loc[3, "APA"])
    g = group_severity(it)
    assert g.loc[0, "PSYCHOSIS"] == 2 and np.isnan(g.loc[2, "PSYCHOSIS"]) and g.loc[2, "AFFECTIVE"] == 0
    assert np.isnan(g.loc[3, "APATHY"]) and g.loc[3, "HYPERACTIVITY"] == 0
    assert sorted(sum(GROUPS.values(), [])) == sorted(NPI_SYMPTOMS)   # every item in exactly one group


def test_visit_table_aligns_by_visit_rank_within_patient():
    raw = _raw([(5, 3, 1, {"AGIT": (1, 3)}), (9, 1, 1, {}), (5, 1, 1, {"DEPD": (1, 1)}), (5, 2, 1, {})])
    table = visit_table(raw)
    arrays = {"PI": np.array([[1, 1, 1], [1, 0, 0]], float), "PATID": np.array([5, 9])}
    grid = align(table, arrays, ["AFFECTIVE", "HYPERACTIVITY", "ALL12"])
    assert grid["AFFECTIVE"][0].tolist() == [1, 0, 0]          # visit 1 of patient 5 at t = 0
    assert grid["HYPERACTIVITY"][0].tolist() == [0, 0, 3]
    assert grid["ALL12"][1, 0] == 0 and np.isnan(grid["ALL12"][1, 1])


def _arrays(T=4):
    meta = {"outcomes": {"MMSE": {"low": 0}}, "feature_columns": ["AGE"],
            "standardizer": {"mean": {"AGE": 70.0}, "std": {"AGE": 10.0}}}
    arrays = {"Y": np.array([[[28], [27], [26], [25]]]), "MU": np.ones((1, T, 1)), "PI": np.ones((1, T)),
              "tau": np.array([[[0.0, 0], [1.0, 1], [2.0, 1], [3.1, 1.1]]]), "X": np.zeros((1, T, 1)),
              "M": np.ones((1, T, 1)), "PATID": np.array([7])}
    return arrays, meta


def test_lagged_pairs_and_onset_coding():
    arrays, meta = _arrays()
    p1, p2 = visit_pairs(arrays, meta), visit_pairs(arrays, meta, lag=2)
    assert len(p1) == 3 and len(p2) == 2
    assert p2.iloc[0]["MMSE_change"] == 2 and p2.iloc[0]["gap"] == 2.0     # 28 -> 26, oriented worse = +
    grid = {"PSYCHOSIS": np.array([[0.0, 0.0, 2.0, np.nan]])}
    g1 = add_groups(p1, grid, ["PSYCHOSIS"], lag=1)
    assert g1["PSYCHOSIS_onset"].tolist()[:2] == [0.0, 1.0]                 # 0->0 none, 0->2 onset
    assert np.isnan(g1["PSYCHOSIS_onset"].iloc[2])                          # present at t: not at risk
    assert g1["PSYCHOSIS_change"].iloc[1] == 2.0
    assert g1["PSYCHOSIS_prev_slope"].iloc[1] == 0.0                         # 0 -> 0 over the previous year
    g2 = add_groups(p2, grid, ["PSYCHOSIS"], lag=2)
    assert g2["PSYCHOSIS_change"].iloc[0] == 2.0


def test_cluster_logit_recovers_odds_ratio():
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-1.0 + 0.7 * x)))).astype(float)
    beta, se, p, G = cluster_logit(y, np.column_stack([np.ones(n), x]), np.arange(n) // 3)
    assert abs(beta[1] - 0.7) < 3 * se[1] and p[1] < 1e-10 and G == 2000


def test_change_model_finds_planted_cognition_link():
    rng = np.random.default_rng(1)
    n = 3000
    d = pd.DataFrame({"PATID": np.arange(n) // 3, "t": np.arange(n) % 3, "gap": rng.uniform(0.6, 1.8, n),
                      "age": rng.normal(72, 8, n), "dx": "normal", "lag": 1,
                      "cognition_comp_now": rng.normal(size=n), "function_comp_now": rng.normal(size=n),
                      "APATHY_now": rng.poisson(1, n).astype(float)})
    d["APATHY_change"] = 0.5 * (d["cognition_comp_now"] - d["cognition_comp_now"].mean()) / d["cognition_comp_now"].std() \
        + rng.normal(size=n)
    tab = pd.DataFrame(change_model(d, "APATHY")).set_index("term")
    assert abs(tab.loc["cognition", "coef"] - 0.5) < 0.1 and tab.loc["cognition", "p"] < 1e-6
    assert abs(tab.loc["function", "coef"]) < 0.1
