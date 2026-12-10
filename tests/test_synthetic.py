"""Step 3: semi-synthetic data keep the real structure and contain exactly the planted links."""
import numpy as np

from alzheimers_trajectory_mapping.synthetic import NULL, PLANTED, make_semisynthetic, reference_stats, simulate_latent

NAMES = ["PSMS", "IADL", "NPIQ_SEV", "NPIQ_COUNT", "MMSE"]
LOW = {"PSMS": 6, "IADL": 8, "NPIQ_SEV": 0, "NPIQ_COUNT": 0, "MMSE": 0}
N_ = {"PSMS": 24, "IADL": 23, "NPIQ_SEV": 36, "NPIQ_COUNT": 12, "MMSE": 30}
DOM = {"PSMS": "A", "IADL": "A", "NPIQ_SEV": "B", "NPIQ_COUNT": "B", "MMSE": "C"}


def fake(N=400, T=6, seed=0):
    rng = np.random.default_rng(seed)
    cols = ["AGE", "D1_DEMENTED"] + [f"OUT_{k}" for k in NAMES] + ["C1_GDS", "C1_SS_TRAILA", "C1_CDRMEM", "C1_CDRGLOB", "LITERACY"]
    meta = {"feature_columns": cols, "category_blocks": {"DEMOGRAPHIC": [0, 1], "CLINICAL": [1, 2], "ABC_HISTORY": [2, len(cols)]},
            "outcomes": {k: {"domain": DOM[k], "low": LOW[k], "high": LOW[k] + N_[k], "n": N_[k]} for k in NAMES},
            "standardizer": {"mean": {c: 5.0 for c in cols}, "std": {c: 2.0 for c in cols}}}
    lengths = rng.integers(1, T + 1, N)
    PI = (np.arange(T)[None] < lengths[:, None]).astype(np.float32)
    t = np.cumsum(rng.uniform(0.6, 1.5, (N, T)), 1)
    t = ((t - t[:, :1]) * PI).astype(np.float32)
    arr = {"X": rng.normal(size=(N, T, len(cols))).astype(np.float32),
           "M": (rng.random((N, T, len(cols))) > 0.2).astype(np.float32),
           "tau": np.stack([t, np.zeros_like(t)], -1), "PI": PI,
           "MU": ((rng.random((N, T, 5)) > 0.15) * PI[..., None]).astype(np.float32),
           "Y": (rng.integers(0, 10, (N, T, 5)) * PI[..., None]).astype(np.int64),
           "S": rng.integers(0, 3, (N, 2)), "PATID": np.arange(N)}
    return arr, meta


def _cross_slope(lat, PI, src, tgt):
    """Regression of the next-visit change of tgt on all three current levels; coefficient of src."""
    ok = (PI[:, :-1] > 0) & (PI[:, 1:] > 0)
    d = lat[:, 1:, tgt][ok] - lat[:, :-1, tgt][ok]
    X = np.column_stack([np.ones(ok.sum())] + [lat[:, :-1, j][ok] for j in range(3)])
    return np.linalg.lstsq(X, d, rcond=None)[0][1 + src]


def test_planted_links_and_null():
    arr, meta = fake(N=3000)
    ref = reference_stats(arr, meta)
    lat_l = simulate_latent(arr, meta, ref, PLANTED, np.random.default_rng(1))
    lat_n = simulate_latent(arr, meta, ref, NULL, np.random.default_rng(1))
    A, B, C = 0, 1, 2
    assert _cross_slope(lat_l, arr["PI"], C, A) > 0.25           # strong planted link (~0.35 per year)
    assert 0.05 < _cross_slope(lat_l, arr["PI"], C, B) < 0.2       # weak planted link (~0.12)
    for src, tgt in [(A, C), (B, A), (A, B), (B, C)]:
        assert abs(_cross_slope(lat_l, arr["PI"], src, tgt)) < 0.05
    for src, tgt in [(C, A), (C, B), (A, C)]:
        assert abs(_cross_slope(lat_n, arr["PI"], src, tgt)) < 0.05


def test_structure_is_kept():
    arr, meta = fake()
    out = make_semisynthetic({"train": arr, "val": arr}, meta, PLANTED, seed=0)["val"]
    for k in ("PI", "MU", "M", "tau", "S", "PATID"):
        assert np.array_equal(out[k], arr[k])
    assert np.array_equal(out["X"][..., :2], arr["X"][..., :2])         # non-ABC inputs untouched
    abc = slice(*meta["category_blocks"]["ABC_HISTORY"])
    assert np.all(out["X"][..., abc][arr["M"][..., abc] == 0] == 0)    # missing stays missing
    for k, name in enumerate(NAMES):
        assert out["Y"][..., k].min() >= 0 and out["Y"][..., k].max() <= N_[name]
        col = meta["feature_columns"].index(f"OUT_{name}")
        seen = arr["M"][..., col] > 0
        expect = (out["Y"][..., k] + LOW[name] - 5.0) / 2.0
        assert np.allclose(out["X"][..., col][seen], expect[seen], atol=1e-5)
