"""Step 3 of the paper plan: semi-synthetic data with known ABC links, to test whether the scramble test
recovers the links that exist and only those.

Semi-synthetic: real patients, real visit times, real missingness (masks), real non-ABC inputs (demographic,
clinical, biomarker, genomic, social, caregiver) and static covariates. Replaced: the five outcomes and every
ABC-history input, generated from simulated latent domain severities with planted links.

Latent severity per domain d = (A function, B behavior, C cognition), higher = worse, starting from the patient's
real baseline (z-scored) plus noise, evolving over the real gaps (Euler steps of 0.1 year):
    dd_D = (mu + kappa * d_D + sum_{D'} W[D <- D'] * d_D') dt + sigma dW
Outcomes: real-scale centre and spread of each score, plus measurement noise, rounded and clipped to the range
(floor effects arise naturally). ABC-history inputs: noisy proxies of their own domain; CDR boxes mix cognition
and function as in reality; the OUT_* inputs are the simulated scores themselves.
"""

import numpy as np

from .domains import DOMAIN_INPUTS, domain_history_columns

DOMAINS = ("A", "B", "C")
PLANTED = {("A", "C"): 0.35, ("B", "C"): 0.12}         # W[target <- source] per SD per year
NULL = {}


def domain_of_outcomes(meta):
    return [meta["outcomes"][k]["domain"] for k in meta["outcomes"]]


def _baseline_z(arr, meta, ref):
    """Real first observed score per outcome, z-scored with reference (training) statistics; NaN if none."""
    Y, MU = arr["Y"].astype(float), arr["MU"]
    first = np.where(MU.any(1), MU.argmax(1), -1)                                        # (N, K)
    rows = np.arange(len(Y))[:, None]
    y0 = np.where(first >= 0, Y[rows, np.maximum(first, 0), np.arange(Y.shape[2])], np.nan)
    return (y0 - ref["mean"]) / ref["sd"]


def reference_stats(train, meta):
    """Mean and SD of each outcome (shifted scale) over observed training visits."""
    Y, MU = train["Y"].astype(float), train["MU"] > 0
    mean = np.array([Y[..., k][MU[..., k]].mean() for k in range(Y.shape[2])])
    sd = np.array([Y[..., k][MU[..., k]].std() for k in range(Y.shape[2])])
    return {"mean": mean, "sd": sd}


def simulate_latent(arr, meta, ref, links, rng, mu=0.15, kappa=0.08, sigma=0.20, init_noise=0.3, step=0.1):
    """Latent severities (N, T, 3) at the real visit times; starts from the real baseline."""
    z = _baseline_z(arr, meta, ref)
    dom = domain_of_outcomes(meta)
    sign = np.array([-1.0 if k == "MMSE" else 1.0 for k in meta["outcomes"]])     # higher = worse
    N, T = arr["PI"].shape
    d0 = np.zeros((N, 3))
    for j, D in enumerate(DOMAINS):
        cols = [k for k, dk in enumerate(dom) if dk == D]
        vals = z[:, cols] * sign[cols]
        cnt = (~np.isnan(vals)).sum(1)
        v = np.where(cnt > 0, np.nansum(vals, 1) / np.maximum(cnt, 1), np.nan)
        d0[:, j] = np.where(np.isnan(v), rng.normal(0, 1, N), v) + rng.normal(0, init_noise, N)
    W = np.zeros((3, 3))
    for (tgt, src), w in links.items():
        W[DOMAINS.index(tgt), DOMAINS.index(src)] = w
    t_abs = arr["tau"][..., 0].astype(float)
    lat = np.zeros((N, T, 3))
    lat[:, 0] = d0
    d = d0.copy()
    for t in range(1, T):
        gap = np.where(arr["PI"][:, t] > 0, t_abs[:, t] - t_abs[:, t - 1], 0.0)
        n_steps = int(np.ceil(gap.max() / step)) if gap.max() > 0 else 0
        h = gap / max(n_steps, 1)
        for _ in range(n_steps):
            drift = mu + kappa * d + d @ W.T
            d = d + drift * h[:, None] + sigma * np.sqrt(h)[:, None] * rng.normal(size=d.shape)
        lat[:, t] = d
    return lat * arr["PI"][..., None]


def simulate_outcomes(arr, meta, lat, rng, scale, noise=0.35):
    """Bounded integer scores (shifted scale 0..n) from the latent severities. Each score's worse-is-higher signal
    s = d_D + noise is mapped through the real training distribution of that score (quantile mapping), with the
    baseline mean and SD of s from training patients (`scale`): the synthetic scores have the real floor effects
    and spread at baseline and drift with the latent severity afterwards."""
    from scipy.stats import norm
    names, dom = list(meta["outcomes"]), domain_of_outcomes(meta)
    Y = np.zeros(arr["Y"].shape, dtype=np.int64)
    for k, (name, D) in enumerate(zip(names, dom)):
        sig = lat[..., DOMAINS.index(D)] + noise * rng.normal(size=lat.shape[:2])
        u = norm.cdf((sig - scale["mean"][k]) / scale["sd"][k])
        q = scale["quantiles"][k]                                     # sorted real scores, worse = higher
        y = q[np.clip((u * len(q)).astype(int), 0, len(q) - 1)]
        Y[..., k] = (meta["outcomes"][name]["n"] - y) if name == "MMSE" else y
    return Y * (arr["PI"][..., None] > 0)


def outcome_scale(train, meta, lat_train, noise=0.35):
    """Baseline mean/SD of the latent signal and the sorted real scores (worse = higher) per outcome."""
    names, dom = list(meta["outcomes"]), domain_of_outcomes(meta)
    first = train["PI"][:, 0] > 0
    out = {"mean": [], "sd": [], "quantiles": []}
    for k, (name, D) in enumerate(zip(names, dom)):
        d0 = lat_train[first, 0, DOMAINS.index(D)]
        out["mean"].append(d0.mean())
        out["sd"].append(np.sqrt(d0.var() + noise ** 2))
        y = train["Y"][..., k][train["MU"][..., k] > 0].astype(int)
        y = (meta["outcomes"][name]["n"] - y) if name == "MMSE" else y
        out["quantiles"].append(np.sort(y))
    return out


def simulate_history(arr, meta, Y, lat, rng, noise=0.7):
    """ABC-history inputs (standardized) at each visit, written into a copy of X (masks unchanged)."""
    X = arr["X"].copy()
    cols = meta["feature_columns"]
    a, b = meta["category_blocks"]["ABC_HISTORY"]
    assigned, _ = domain_history_columns(meta, DOMAIN_INPUTS)
    owner = {i: D for D, idx in assigned.items() for i in idx}
    names = list(meta["outcomes"])
    st = meta["standardizer"]
    N, T = arr["PI"].shape
    A, B, C = (lat[..., j] for j in range(3))
    for i in range(a, b):
        name = cols[i].upper()
        eps = rng.normal(0, noise, (N, T))
        if name.startswith("OUT_") and name[4:] in names:
            k = names.index(name[4:])
            y = Y[..., k] + meta["outcomes"][names[k]]["low"]
            m, sd = st["mean"].get(cols[i]), st["std"].get(cols[i])
            if m is None or not sd:
                m, sd = y[arr["PI"] > 0].mean(), y[arr["PI"] > 0].std() + 1e-9
            x = (y - m) / sd
        elif name.startswith(("C1_CDRMEM", "C1_CDROR", "C1_CDRJU")):
            x = 0.7 * C + 0.3 * A + eps
        elif name.startswith(("C1_CDRCA", "C1_CDRHOB", "C1_CDRPER")):
            x = 0.7 * A + 0.3 * C + eps
        elif name.startswith("C1_CDR"):
            x = 0.5 * (A + C) + eps
        elif i in owner:
            lam = rng.uniform(0.5, 1.0) * rng.choice([-1.0, 1.0])
            x = lam * lat[..., DOMAINS.index(owner[i])] + eps
        else:
            x = eps
        X[..., i] = x * (arr["M"][..., i] > 0)                                       # missing stays 0
    return X


def make_semisynthetic(splits: dict, meta: dict, links: dict, seed=0) -> dict:
    """splits: {"train": arrays, "val": ..., "test": ...}. Returns new arrays with the same keys."""
    ref = reference_stats(splits["train"], meta)
    rngs = {name: np.random.default_rng(seed + 101 * i) for i, name in enumerate(splits)}
    lats = {name: simulate_latent(arr, meta, ref, links, rngs[name]) for name, arr in splits.items()}
    scale = outcome_scale(splits["train"], meta, lats["train"])
    out = {}
    for name, arr in splits.items():
        lat, rng = lats[name], rngs[name]
        Y = simulate_outcomes(arr, meta, lat, rng, scale)
        X = simulate_history(arr, meta, Y, lat, rng)
        new = dict(arr)
        new["Y"], new["X"] = Y, X.astype(arr["X"].dtype)
        out[name] = new
    return out
