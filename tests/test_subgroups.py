"""Step 4: subgroup accuracy helpers."""
import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.subgroups import bootstrap_gain, static_group, subgroup_table


def test_static_group_maps_level_indices():
    meta = {"static_columns": ["A1_SEX"], "static_levels": {"A1_SEX": [0.0, 1.0]}}
    S = np.array([[1], [2], [0]])
    assert list(static_group(S, meta, "A1_SEX", {1.0: "male", 0.0: "female"})) == ["female", "male", "unknown"]


def test_gain_and_flags():
    rng = np.random.default_rng(0)
    n = 4000
    rows = pd.DataFrame({"patient": rng.integers(0, 400, n), "outcome": "MMSE", "base_crps": 1.0,
                         "covered": 0.9, "grp": "a"})
    rows["grp"] = np.where(rows["patient"] < 200, "a", "b")
    rows["crps"] = np.where(rows["grp"] == "a", 0.8, 0.95)          # 20% vs 5% reduction
    gain, lo, hi = bootstrap_gain(rows[rows.grp == "a"], n_boot=200)
    assert np.isclose(gain, 20) and lo <= 20 <= hi
    t = subgroup_table(rows, ["grp"], n_boot=100).set_index("group")
    assert np.isclose(t.loc["all", "overall_gain_%"], 12.5, atol=1.5)
    assert not t.loc["a", "flag"] and t.loc["b", "flag"]            # 5% < half of 12.5%
