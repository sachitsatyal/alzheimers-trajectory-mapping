"""Step 2: early identification metrics, baseline odds ratios, latent class mixed model."""
import numpy as np
import pandas as pd

from alzheimers_trajectory_mapping.subtype_benchmark import (early_identification, fit_lcmm, lcmm_posterior,
                                                             lcmm_stats, logistic_fit, match_to, online_lcmm)


def simulate(N=600, T=6, seed=0):
    """Three classes with different slopes on two outcomes, random intercepts, irregular visits, missing values."""
    rng = np.random.default_rng(seed)
    cls = rng.choice(3, N, p=[0.4, 0.4, 0.2])
    slopes = np.array([[0.0, 0.0], [1.0, -1.0], [3.0, -2.5]])
    lengths = rng.integers(2, T + 1, N)
    PI = (np.arange(T)[None] < lengths[:, None]).astype(float)
    t = np.cumsum(rng.uniform(0.7, 1.3, (N, T)), 1)
    t = (t - t[:, :1]) * PI
    b = rng.normal(0, 1.5, (N, 2))
    Y = 10 + b[:, None, :] + slopes[cls][:, None, :] * t[..., None] + rng.normal(0, 0.8, (N, T, 2))
    MU = ((rng.random((N, T, 2)) > 0.1) * PI[..., None]).astype(float)
    return {"tau": np.stack([t, np.zeros_like(t)], -1), "Y": Y * PI[..., None], "MU": MU, "PI": PI}, cls


def test_lcmm_recovers_planted_classes():
    arr, cls = simulate()
    st = lcmm_stats(arr, [0, 1])
    fit = fit_lcmm(st, J=3, starts=3, seed=0)
    hard = lcmm_posterior(fit, st).argmax(1)
    assert (match_to(cls, hard, 3) == cls).mean() > 0.85
    assert np.allclose(sorted(fit["pi"]), [0.2, 0.4, 0.4], atol=0.07)
    assert np.allclose(np.sqrt(fit["tau2"]), 1.5, atol=0.3) and np.allclose(np.sqrt(fit["sig2"]), 0.8, atol=0.15)


def test_lcmm_early_posterior_uses_only_first_visits():
    arr, _ = simulate(N=100)
    st = lcmm_stats(arr, [0, 1])
    fit = fit_lcmm(st, J=3, starts=1)
    on = online_lcmm(fit, arr, [0, 1], 3)
    changed = {k: v.copy() for k, v in arr.items()}
    changed["Y"][:, 2:] += 50.0                                   # change visits 3+
    on2 = online_lcmm(fit, changed, [0, 1], 3)
    assert np.allclose(on[:, :2], on2[:, :2]) and not np.allclose(on[:, 2], on2[:, 2])
    assert np.allclose(on.sum(-1), 1)


def test_early_identification_precision_and_recall():
    hard = np.array([0, 0, 1, 1, 2, 2])
    online = np.zeros((6, 5, 3))
    online[np.arange(6), :, [0, 1, 1, 1, 2, 0]] = 1.0             # after any k: two mistakes
    table, conf = early_identification(online, hard, np.full(6, 5), {0: "a", 1: "b", 2: "c"}, max_k=2)
    assert np.isclose(table.loc[1, "accuracy_%"], 100 * 4 / 6)
    assert np.isclose(table.loc[1, "a_recall_%"], 50) and np.isclose(table.loc[1, "a_PPV_%"], 50)
    assert np.isclose(table.loc[1, "b_recall_%"], 100) and np.isclose(table.loc[1, "b_PPV_%"], 100 * 2 / 3)
    assert conf[1].to_numpy().sum() == 6


def test_logistic_regression_recovers_coefficients():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(4000, 2))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(-0.5 + 1.0 * X[:, 0] - 0.7 * X[:, 1])))).astype(float)
    beta, se = logistic_fit(X, y)
    assert np.allclose(beta, [-0.5, 1.0, -0.7], atol=0.12) and np.all(se < 0.06)
