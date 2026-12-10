"""Phase 3 (D32): multi-year forecasts use only information up to the origin visit."""
import numpy as np
import torch

from alzheimers_trajectory_mapping.evaluate import model_pmfs
from alzheimers_trajectory_mapping.horizons import (change_distributions_h, horizon_gap, horizon_targets,
                                                    last_two_trend, model_pmfs_h)
from alzheimers_trajectory_mapping.model import ABCModel

META = {
    "category_blocks": {"DEMOGRAPHIC": [0, 2], "CLINICAL": [2, 5], "ABC_HISTORY": [5, 8]},
    "static_columns": ["A1_SEX"], "static_levels": {"A1_SEX": [0.0, 1.0]},
    "outcomes": {"PSMS": {"domain": "A", "n": 24}, "IADL": {"domain": "A", "n": 23},
                 "NPIQ_SEV": {"domain": "B", "n": 36}, "NPIQ_COUNT": {"domain": "B", "n": 12},
                 "MMSE": {"domain": "C", "n": 30}},
}
CFG = {"d": 16, "encoder_layers": 1, "encoder_heads": 2, "encoder_ff": 32, "dropout": 0.0,
       "time2vec_k": 4, "latent_blocks": {"S": 2, "A": 2, "B": 2, "C": 2}, "velocity_hidden": 16, "ode_steps": 4,
       "decoder_hidden": 16, "decoder_dropout": 0.0, "kappa_min": 0.01, "deterministic": True,
       "n_subtypes": 3, "subtype_embedding_dim": 4, "membership_hidden": 8, "decoder_anchor": True}


def batch(B=4, T=5):
    g = torch.Generator().manual_seed(0)
    pi = torch.ones(B, T)
    pi[1, 3:] = 0
    t_abs = torch.cumsum(torch.rand(B, T, generator=g) + 0.5, dim=1) - 0.5
    gap = torch.cat([t_abs[:, 1:] - t_abs[:, :-1], torch.zeros(B, 1)], 1)
    return {"X": torch.randn(B, T, 8, generator=g), "M": torch.ones(B, T, 8),
            "tau": torch.stack([t_abs, torch.zeros_like(t_abs)], -1),
            "dt_next": gap * pi * torch.cat([pi[:, 1:], torch.zeros(B, 1)], 1),
            "Y": torch.randint(0, 12, (B, T, 5), generator=g), "MU": torch.ones(B, T, 5) * pi[..., None],
            "PI": pi, "S": torch.tensor([[1], [2], [0], [1]])}


def model():
    torch.manual_seed(0)
    return ABCModel(META, CFG).eval()


def test_targets_and_gap_for_horizon_two():
    b = batch()
    y, mu, fp = horizon_targets(b["Y"], b["MU"], b["PI"], 2)
    assert torch.equal(y[:, 0], b["Y"][:, 2])
    assert fp[0].tolist() == [1, 1, 1, 0, 0] and fp[1].tolist() == [1, 0, 0, 0, 0]
    gap = horizon_gap(b["tau"][..., 0], b["PI"], 2)
    assert torch.allclose(gap[0, 0], b["tau"][0, 2, 0] - b["tau"][0, 0, 0])
    assert gap[1, 1] == 0


def test_horizon_one_matches_one_step_evaluation():
    m, b = model(), batch()
    with torch.no_grad():
        p1, y1, mu1 = model_pmfs(m, b, 1)
        p2, y2, mu2 = model_pmfs_h(m, b, 1, 1)
    for a, c in zip(p1, p2):
        assert torch.allclose(a, c, atol=1e-6)
    assert torch.equal(y1, y2) and torch.equal(mu1, mu2)


def test_two_year_forecast_never_reads_the_skipped_visit():
    m, b = model(), batch()
    b2 = {k: v.clone() for k, v in b.items()}
    b2["X"][:, 1] += 5.0                       # change everything about visit 1 ...
    b2["Y"][:, 1] = (b2["Y"][:, 1] + 7) % 12
    with torch.no_grad():
        p, _, _ = model_pmfs_h(m, b, 1, 2)
        q, _, _ = model_pmfs_h(m, b2, 1, 2)
    for a, c in zip(p, q):                      # ... the forecast of visit 2 made at visit 0 is unchanged
        assert torch.allclose(a[:, 0], c[:, 0], atol=1e-6)
    assert not torch.allclose(p[4][:, 1], q[4][:, 1])   # forecasts made at visit 1 do change


def test_longer_horizon_integrates_longer():
    m, b = model(), batch()
    with torch.no_grad():
        m.dynamics.W["A_from_C"].fill_(0.5)
        p1, _, _ = model_pmfs_h(m, b, 1, 1)
        p3, _, _ = model_pmfs_h(m, b, 1, 3)
    assert not torch.allclose(p1[0][:, 0], p3[0][:, 0])


def test_trend_and_change_distribution_helpers():
    Y = np.array([[[10], [12], [0], [16]]]); MU = np.array([[[1], [1], [0], [1]]], float)
    t = np.array([[0.0, 1.0, 2.0, 3.0]])
    value, has, slope, when = last_two_trend(Y, MU, t)
    assert value[0, 2, 0] == 12 and slope[0, 2, 0] == 2.0 and when[0, 2, 0] == 1.0 and has[0, 0, 0]
    train = {"Y": np.array([[[1], [2], [4]], [[3], [3], [3]]]), "MU": np.ones((2, 3, 1)), "PI": np.ones((2, 3))}
    deltas, marg = change_distributions_h(train, [5], 2)
    assert deltas[0][5 + 3] == deltas[0][5] > deltas[0][6]                     # observed changes: +3 and 0
    assert abs(deltas[0].sum() - 1) < 1e-9 and abs(marg[0].sum() - 1) < 1e-9


def test_horizon_training_term_has_gradients_through_the_dynamics():
    from alzheimers_trajectory_mapping.horizons import horizon_forward, horizon_nll
    torch.manual_seed(0)
    m = ABCModel(META, {**CFG, "deterministic": False})
    b = batch()
    resp = torch.full((4, 3), 1 / 3)
    loss, n = horizon_nll(m, b, horizon_forward(m, b, 2, 2), resp, 2)
    assert torch.isfinite(loss) and n == 10         # visits two steps later: 3 origins x 3 full patients + 1
    loss.backward()
    assert m.dynamics.fields["A"][0].weight.grad is not None
    assert m.dynamics.steps == 4                    # restored after the longer integration
