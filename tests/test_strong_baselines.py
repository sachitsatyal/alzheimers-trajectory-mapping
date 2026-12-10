"""Step 1 baselines: same forecast positions as the model, valid distributions, causal GRU, sane mixed model."""
import numpy as np
import pytest

from alzheimers_trajectory_mapping.strong_baselines import (discretize_normal, fit_lmm, gbm_forecasts,
                                                            history_features, lmm_forecasts, lmm_predict,
                                                            positions)

N_LIST = [24, 23, 36, 12, 30]
NAMES = ["PSMS", "IADL", "NPIQ_SEV", "NPIQ_COUNT", "MMSE"]


def fake(B=40, T=6, P=6, seed=0):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, T + 1, B)
    PI = (np.arange(T)[None, :] < lengths[:, None]).astype(np.float32)
    t_abs = np.cumsum(rng.uniform(0.6, 1.5, (B, T)), 1) - 0.8
    t_abs = (t_abs - t_abs[:, :1]) * PI
    MU = (rng.random((B, T, 5)) > 0.2) * PI[..., None]
    base = rng.integers(0, 8, (B, 1, 5))
    Y = np.clip(base + (t_abs[..., None] * rng.integers(0, 3, (B, 1, 5))).round(), 0, np.array(N_LIST)) * PI[..., None]
    return {"X": rng.normal(size=(B, T, P)).astype(np.float32), "M": (rng.random((B, T, P)) > 0.3).astype(np.float32),
            "tau": np.stack([t_abs, np.zeros_like(t_abs)], -1).astype(np.float32), "Y": Y.astype(np.int64),
            "MU": MU.astype(np.float32), "PI": PI, "S": rng.integers(0, 3, (B, 2)).astype(np.int64)}


def test_positions_match_model_rule():
    a = fake()
    for h in (1, 2, 3):
        for k in range(5):
            b, t, y, gap = positions(a, h, k)
            expect = 0
            for bi in range(len(a["PI"])):
                for ti in range(a["PI"].shape[1] - h):
                    expect += a["PI"][bi, ti] * a["PI"][bi, ti + h] * a["MU"][bi, ti + h, k] > 0
            assert len(b) == expect
            assert np.all(a["PI"][b, t + h] > 0) and np.all(gap > 0)
            assert np.array_equal(y, a["Y"][b, t + h, k])


def test_history_uses_only_the_past():
    a = fake()
    value, age, slope = history_features(a)
    b2 = {k: v.copy() for k, v in a.items()}
    b2["Y"][:, 3:] = 99                         # change the future
    v2, a2, s2 = history_features(b2)
    assert np.array_equal(np.nan_to_num(value[:, :3], nan=-1), np.nan_to_num(v2[:, :3], nan=-1))
    assert np.array_equal(slope[:, :3], s2[:, :3])


def test_discretized_normal_is_a_distribution():
    pmf = discretize_normal(np.array([-3.0, 5.0, 40.0]), np.array([1.0, 4.0, 2.0]), 30)
    assert pmf.shape == (3, 31) and np.allclose(pmf.sum(1), 1)
    assert pmf[0].argmax() == 0 and pmf[2].argmax() == 30


def test_mixed_model_recovers_simulated_parameters():
    rng = np.random.default_rng(1)
    P, n = 400, 5
    pid = np.repeat(np.arange(P), n)
    time = np.tile(np.arange(n, dtype=float), P) + rng.uniform(0, 0.3, P * n)
    age0 = np.repeat(rng.normal(size=P), n)
    b0, b1 = rng.normal(0, 2.0, P), rng.normal(0, 0.5, P)
    y = 10 + 1.0 * time + 0.5 * age0 + b0[pid] + b1[pid] * time + rng.normal(0, 1.0, P * n)
    fit = fit_lmm(pid, time, y, age0)
    assert abs(fit["beta"][0] - 10) < 0.5 and abs(fit["beta"][1] - 1.0) < 0.15
    assert abs(np.sqrt(fit["sigma2"]) - 1.0) < 0.15
    assert abs(np.sqrt(fit["G"][0, 0]) - 2.0) < 0.4 and abs(np.sqrt(fit["G"][1, 1]) - 0.5) < 0.15
    m0, v0 = lmm_predict(fit, np.array([]), np.array([]), 0.0, 2.0)          # no data: population prior
    assert abs(m0 - (fit["beta"][0] + 2 * fit["beta"][1])) < 1e-9
    m1, v1 = lmm_predict(fit, np.array([0.0, 1.0]), np.array([20.0, 21.0]), 0.0, 2.0)
    assert m1 > m0 + 5 and v1 < v0                                            # data pull the forecast and shrink it


def test_gbm_and_lmm_score_every_position():
    tr, va = fake(seed=0), fake(B=15, seed=1)
    for fn in (lambda: gbm_forecasts(tr, va, N_LIST, NAMES, (1, 2), max_iter=20, log=lambda *a: None),
               lambda: lmm_forecasts(tr, va, N_LIST, NAMES, 0, (1, 2), log=lambda *a: None)):
        rows = fn()
        for (name, h), sub in rows.groupby(["outcome", "h"]):
            assert len(sub) == len(positions(va, h, NAMES.index(name))[0])
        assert rows["crps"].ge(0).all() and rows["covered"].isin([0, 1]).all()


def test_gru_is_causal_and_trains():
    torch = pytest.importorskip("torch")
    from alzheimers_trajectory_mapping.gru_baseline import GRUBaseline, gru_forecasts, gru_loss
    a = fake(B=6, T=5, P=4)
    meta = {"feature_columns": [f"x{i}" for i in range(4)], "static_columns": ["s0", "s1"],
            "static_levels": {"s0": [0.0, 1.0], "s1": [0.0, 1.0]},
            "outcomes": {k: {"n": n} for k, n in zip(NAMES, N_LIST)}}
    t = {k: torch.from_numpy(v).float() if k not in ("Y", "S") else torch.from_numpy(v).long() for k, v in a.items()}
    torch.manual_seed(0)
    model = GRUBaseline(meta, d=16, layers=1, dropout=0.0, head_hidden=16).eval()
    p, kappa = model(t, 1)
    assert p.shape == (6, 5, 5) and torch.all((p > 0) & (p < 1)) and torch.all(kappa > 0)
    t2 = {k: v.clone() for k, v in t.items()}
    t2["X"][:, 3:] += 5.0
    t2["Y"][:, 3:] = 0
    p2, _ = model(t2, 1)
    assert torch.allclose(p[:, :3], p2[:, :3])                               # visits after t are never read
    loss = gru_loss(model.train(), t)
    loss.backward()
    assert torch.isfinite(loss)
    rows = gru_forecasts(model, t, "cpu", (1, 2))
    for (name, h), sub in rows.groupby(["outcome", "h"]):
        assert len(sub) == len(positions(a, h, NAMES.index(name))[0])


def test_scoring_matches_the_model_evaluation():
    pytest.importorskip("torch")
    from alzheimers_trajectory_mapping.evaluate import score_pmf
    from alzheimers_trajectory_mapping.strong_baselines import score_rows
    rng = np.random.default_rng(3)
    pmf = rng.random((50, 13)); pmf /= pmf.sum(1, keepdims=True)
    y = rng.integers(0, 13, 50)
    a, b = score_rows(pmf, y), score_pmf(pmf, y)
    for key in ("crps", "abs_err", "covered"):
        assert np.allclose(a[key], b[key])
