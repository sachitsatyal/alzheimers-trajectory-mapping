"""D36: one rule for all six ABC links."""
import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.all_links import LINKS, link_estimates, model_links, verdicts


def _pairs(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"PATID": np.arange(n) // 3, "t": np.arange(n) % 3, "gap": rng.uniform(0.6, 1.8, n),
                      "age": rng.normal(72, 8, n), "dx": rng.choice(["normal", "MCI/other", "dementia"], n),
                      "cognition_comp_now": rng.normal(size=n), "function_comp_now": rng.normal(size=n)})
    d["NPIQ_SEV_now"] = rng.poisson(2, n).astype(float)
    for o in ["IADL", "PSMS", "NPIQ_COUNT", "MMSE"]:
        d[f"{o}_now"] = rng.normal(size=n)
    for o in ["PSMS", "NPIQ_SEV", "NPIQ_COUNT", "MMSE"]:
        d[f"{o}_change"] = rng.normal(size=n)
    d["IADL_change"] = 0.6 * (d["cognition_comp_now"] - d["cognition_comp_now"].mean()) + rng.normal(size=n)
    return d


def test_link_estimates_recover_only_the_planted_link():
    est = link_estimates(_pairs(), label="lag1+history")
    assert set(zip(est.source, est.target)) == set(LINKS)
    hit = est[(est.source == "cognition") & (est.outcome == "IADL")].iloc[0]
    assert hit.p < 1e-10 and 0.4 < hit["std"] < 0.6
    assert (est[~((est.source == "cognition") & (est.outcome == "IADL"))].p > 1e-4).all()


def _frame(rows):
    return pd.DataFrame([dict(source=s, outcome=o, analysis=a, coef=c, p=p) for s, o, a, c, p in rows])


def test_verdict_rule():
    train = _frame([("cognition", "IADL", "lag1+history", 0.5, 1e-6), ("cognition", "IADL", "lag2", 0.6, 1e-6),
                    ("function", "MMSE", "lag1+history", 0.3, 0.001), ("function", "MMSE", "lag2", 0.2, 0.02)])
    val = _frame([("cognition", "IADL", "lag1+history", 0.4, 0.01), ("cognition", "IADL", "lag2", 0.5, 0.2),
                  ("function", "MMSE", "lag1+history", 0.1, 0.4), ("function", "MMSE", "lag2", 0.1, 0.5)])
    sens = _frame([("cognition", "IADL", "lag1+history|same_informant", 0.45, 1e-5),
                   ("cognition", "IADL", "lag1+history|meds", 0.30, 1e-4),
                   ("function", "MMSE", "lag1+history|same_informant", 0.1, 0.2),
                   ("function", "MMSE", "lag1+history|meds", 0.3, 0.01)])
    rows = []
    for run in ("r1", "r2", "r3"):
        for h, pct in ((1, 8.0), (2, 9.0), (3, 7.0)):
            rows.append(dict(run=run, history="C", outcome="IADL", h=h, pct=pct + int(run[1]) * 0.1, abs_change=0.1))
    model = model_links(pd.DataFrame(rows))
    v = verdicts(train, val, sens, model).set_index("link")
    assert v.loc["cognition -> function", "verdict"] == "Robust"
    assert v.loc["function -> cognition", "verdict"] == "Weak"      # train only; same-informant estimate shrinks
    assert v.loc["behavior -> cognition", "verdict"] == "None"
