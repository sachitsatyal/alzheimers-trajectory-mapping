"""Phase 2: the domain-separated encoder keeps each latent block to its own domain's inputs,
so cross-domain influence on forecasts can only travel through the coupling W."""
import torch

from alzheimers_trajectory_mapping.loss import compute_loss
from alzheimers_trajectory_mapping.model import ABCModel

# columns 0-1 demographic, 2-4 clinical, 5-9 ABC history (A, A, B, C, C)
META = {
    "category_blocks": {"DEMOGRAPHIC": [0, 2], "CLINICAL": [2, 5], "ABC_HISTORY": [5, 10]},
    "feature_columns": ["AGE", "EDUC", "D1_DEMENTED", "B1_BPSYS", "A5_DIABET",
                        "OUT_PSMS", "OUT_IADL", "OUT_NPIQ_SEV", "OUT_MMSE", "C1_SS_TRAILB"],
    "static_columns": ["A1_SEX"], "static_levels": {"A1_SEX": [0.0, 1.0]},
    "outcomes": {"PSMS": {"domain": "A", "n": 24}, "IADL": {"domain": "A", "n": 23},
                 "NPIQ_SEV": {"domain": "B", "n": 36}, "NPIQ_COUNT": {"domain": "B", "n": 12},
                 "MMSE": {"domain": "C", "n": 30}},
}
CFG = {"d": 16, "encoder_layers": 1, "encoder_heads": 2, "encoder_ff": 32, "dropout": 0.0,
       "time2vec_k": 4, "latent_blocks": {"S": 2, "A": 2, "B": 2, "C": 2}, "velocity_hidden": 16, "ode_steps": 4,
       "decoder_hidden": 16, "decoder_dropout": 0.0, "kappa_min": 0.01,
       "n_subtypes": 3, "subtype_embedding_dim": 4, "membership_hidden": 8,
       "encoder_mode": "domain_separated", "domain_d": 8, "domain_layers": 1, "domain_heads": 2,
       "decoder_reads_shared": False}
A_OUT, C_COLS = [0, 1], [8, 9]          # outcome indices of function; input columns of cognition


def batch(B=4, T=5):
    g = torch.Generator().manual_seed(0)
    pi = torch.ones(B, T)
    pi[1, 3:] = 0
    return {"X": torch.randn(B, T, 10, generator=g), "M": torch.ones(B, T, 10),
            "tau": torch.rand(B, T, 2, generator=g), "dt_next": (torch.rand(B, T, generator=g) + 0.5) * pi,
            "Y": torch.randint(0, 12, (B, T, 5), generator=g), "MU": torch.ones(B, T, 5) * pi[..., None],
            "PI": pi, "S": torch.tensor([[1], [2], [0], [1]])}


def model(cfg=CFG):
    torch.manual_seed(0)
    return ABCModel(META, cfg)


def with_new_cognition(b):
    b2 = dict(b)
    b2["X"] = b["X"].clone()
    b2["X"][..., C_COLS] = b["X"][..., C_COLS] + 3.0
    return b2


def test_columns_are_split_by_domain():
    enc = model().encoder
    assert enc.columns == {"A": ["OUT_PSMS", "OUT_IADL"], "B": ["OUT_NPIQ_SEV"], "C": ["OUT_MMSE", "C1_SS_TRAILB"]}
    assert enc.categories == ["DEMOGRAPHIC", "CLINICAL"]          # context stream has no ABC history


def test_forward_loss_and_gradients():
    m = model()
    b = batch()
    torch.manual_seed(1)
    out = m(b, n_samples=3)
    assert out["z0"].shape == (3, 4, 5, 8) and out["p"].shape == (3, 3, 4, 5, 5)
    loss, stats = compute_loss(m, b, out, beta=0.01)
    assert torch.isfinite(loss)
    loss.backward()
    for D in ("A", "B", "C"):
        assert m.encoder.inputs[D].weight.grad is not None
    assert m.subtypes.membership[1].weight.grad is not None


def test_cognition_inputs_reach_only_the_cognition_block():
    m = model({**CFG, "deterministic": True}).eval()
    b = batch()
    with torch.no_grad():
        mu1, mu2 = m(b, 1)["mu"], m(with_new_cognition(b), 1)["mu"]
    sl = m.dynamics.slices
    for name in ("S", "A", "B"):
        assert torch.allclose(mu1[..., sl[name]], mu2[..., sl[name]]), name
    assert not torch.allclose(mu1[..., sl["C"]], mu2[..., sl["C"]])


def test_function_forecast_depends_on_cognition_only_through_W():
    m = model({**CFG, "deterministic": True}).eval()
    b, b2 = batch(), with_new_cognition(batch())
    with torch.no_grad():
        p1, p2 = m(b, 1)["p"], m(b2, 1)["p"]          # W starts at zero
        assert torch.allclose(p1[..., A_OUT], p2[..., A_OUT], atol=1e-6)
        m.dynamics.W["A_from_C"].fill_(1.0)            # open the cognition -> function link
        p1, p2 = m(b, 1)["p"], m(b2, 1)["p"]
    assert not torch.allclose(p1[..., A_OUT], p2[..., A_OUT], atol=1e-6)


def test_shared_mode_is_unchanged_default():
    cfg = {k: v for k, v in CFG.items() if k != "encoder_mode"}
    m = model(cfg)
    assert m.encoder_mode == "shared" and m.history is not None
