"""D29: medication parsing, reverse-direction model, onset-aligned matching."""
import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.behavior_checks import medication_flags, onset_aligned, reverse_model


def test_medication_flags_generic_brand_and_missing():
    raw = pd.DataFrame({"A41_PMA": ["Seroquel 25 mg", "lisinopril", None],
                        "A41_PMB": ["SERTRALINE", None, None]})
    f = medication_flags(raw, ["A41_PMA", "A41_PMB"])
    assert f.loc[0, "ANTIPSYCHOTIC"] == 1 and f.loc[0, "ANTIDEPRESSANT"] == 1
    assert f.loc[1, "ANTIPSYCHOTIC"] == 0 and f.loc[1, "ANXIOLYTIC_HYPNOTIC"] == 0
    assert np.isnan(f.loc[2, "ANTIPSYCHOTIC"])                    # no name recorded -> unknown


def test_reverse_model_is_null_when_behavior_does_not_drive_cognition():
    rng = np.random.default_rng(0)
    n = 3000
    d = pd.DataFrame({"PATID": np.arange(n) // 3, "t": 0, "gap": rng.uniform(0.6, 1.8, n), "age": 72.0,
                      "dx": "normal", "lag": 1, "cognition_comp_now": rng.normal(size=n),
                      "function_comp_now": rng.normal(size=n), "MMSE_now": rng.normal(size=n)})
    d["APATHY_now"] = 0.6 * d["cognition_comp_now"] + rng.normal(size=n)   # correlated, but no effect
    d["MMSE_change"] = 0.8 * d["cognition_comp_now"] + rng.normal(size=n)
    r = pd.DataFrame(reverse_model(d, "APATHY")).set_index("term").loc["behavior"]
    assert abs(r["coef"]) < 0.08 and r["p"] > 0.01


def test_onset_aligned_matches_case_to_never_control():
    #            t:   0    1    2    3
    grid = np.array([[0.0, 0.0, 2.0, 1.0],     # case: onset at visit 2
                     [0.0, 0.0, 0.0, 0.0],     # never: control
                     [1.0, 1.0, 0.0, 0.0]])    # present at first visit: neither
    mmse = np.array([[28, 27, 25, 24], [28, 28, 27, 27], [20, 20, 19, 18]], float)
    alive = np.ones((3, 4), bool)
    long = onset_aligned(grid, mmse, alive, np.array([10, 11, 12]), {10: "MCI/other", 11: "MCI/other", 12: "MCI/other"})
    assert set(long["PATID"]) == {10, 11}
    case = long[long.role == "case"].set_index("rel")["MMSE"]
    ctrl = long[long.role == "control"].set_index("rel")["MMSE"]
    assert case[0] == 25 and case[-2] == 28 and ctrl[0] == 27


def test_risk_set_controls_may_develop_symptoms_later_but_never_controls_may_not():
    grid = np.array([[0.0, 2.0, 2.0, 2.0],     # case: onset at visit 1
                     [0.0, 0.0, 0.0, 3.0]])    # symptom-free through visit 1, onset at visit 3
    mmse = np.array([[28, 27, 26, 25], [29, 29, 28, 26]], float)
    alive = np.ones((2, 4), bool)
    dx = {1: "normal", 2: "normal"}
    risk = onset_aligned(grid, mmse, alive, np.array([1, 2]), dx)
    assert set(risk[risk.pair == 1].PATID) == {1, 2}            # patient 2 is a valid risk-set control at visit 1
    never = onset_aligned(grid, mmse, alive, np.array([1, 2]), dx, controls="never")
    assert never.empty or 2 not in set(never[never.role == "control"].PATID)
