"""Step 2 of the paper plan: subtype benchmark (Aim 1).

1. Early identification with precision: after the first k visits, the subtype assigned from the online
   posterior is compared with the final consensus subtype: overall accuracy, recall and precision (PPV) per
   subtype, confusion matrices.
2. Baseline predictors of membership: logistic regressions on enrollment characteristics (each decliner subtype
   vs stable; behavior-escalating vs steady decliner), odds ratios with 95% Wald intervals, training patients,
   replicated in validation patients. Descriptive: the membership network reads visit 1 by design.
3. Latent class mixed model (LCMM) benchmark, the standard statistical approach (as R lcmm::hlme with mixture):
   J latent classes, each with its own quadratic trajectory in years since entry for every outcome; a random
   intercept per patient and outcome; random-intercept and residual variances shared across classes; outcomes
   independent given class and random intercepts. Fitted by EM with several random starts on training patients.
   Compared with our subtypes by BIC over J, agreement (ARI), per-class progression, and early identification.
NumPy/SciPy/pandas/scikit-learn only.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.metrics import adjusted_rand_score

LOG2PI = np.log(2 * np.pi)


# ---------------------------------------------------------------- 1. early identification with precision

def early_identification(online, hard, n_visits, names, max_k=4):
    """online (N, T, J) posterior after each visit; hard (N,) final subtype; names {j: name}.
    Patients with >= max_k + 1 visits. Returns (table, confusion matrices by k)."""
    keep = n_visits >= max_k + 1
    rows, confusion = [], {}
    for k in range(1, max_k + 1):
        early = online[keep, k - 1].argmax(1)
        final = hard[keep]
        row = {"visits_seen": k, "patients": int(keep.sum()), "accuracy_%": 100 * (early == final).mean()}
        for j, name in names.items():
            tp = ((early == j) & (final == j)).sum()
            row[f"{name}_recall_%"] = 100 * tp / max((final == j).sum(), 1)
            row[f"{name}_PPV_%"] = 100 * tp / (early == j).sum() if (early == j).any() else np.nan
            row[f"{name}_assigned"] = int((early == j).sum())
        rows.append(row)
        confusion[k] = pd.crosstab(pd.Series(final, name="final").map(names),
                                   pd.Series(early, name=f"after {k} visit(s)").map(names))
    return pd.DataFrame(rows).set_index("visits_seen"), confusion


# ---------------------------------------------------------------- 2. baseline odds ratios

def logistic_fit(X, y, max_iter=100):
    """Binary logistic regression by Newton-Raphson; returns coefficients and standard errors."""
    X = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-(X @ beta)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(len(beta))
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    return beta, np.sqrt(np.diag(cov))


def baseline_design(df: pd.DataFrame, scale: dict = None):
    """Enrollment predictors. Continuous ones per 1 SD (SDs from training patients when scale is given)."""
    cont = ["age", "MMSE_baseline", "IADL_baseline", "PSMS_baseline", "NPIQ_SEV_baseline"]
    X = pd.DataFrame(index=df.index)
    sc = {}
    for c in cont:
        m, s = (df[c].mean(), df[c].std()) if scale is None else scale[c]
        sc[c] = (m, s)
        X[f"{c} (per SD)"] = (df[c] - m) / s
    X["male"] = (df["male_%"] == 100).astype(float).where(df["male_%"].notna())
    X["APOE e4 carrier"] = df["apoe_e4_carrier"]
    X["MCI/other at entry"] = (df["baseline_dx"] == "MCI/other").astype(float)
    X["dementia at entry"] = (df["baseline_dx"] == "dementia").astype(float)
    return X, sc


def odds_ratios(train: pd.DataFrame, val: pd.DataFrame, contrasts) -> pd.DataFrame:
    """contrasts: list of (label, case subtype name, reference subtype name)."""
    Xtr_all, scale = baseline_design(train)
    Xva_all, _ = baseline_design(val, scale)
    out = []
    for label, case, ref in contrasts:
        res = {}
        for split, d, X in [("train", train, Xtr_all), ("val", val, Xva_all)]:
            sel = d["subtype_name"].isin([case, ref]) & X.notna().all(1)
            beta, se = logistic_fit(X[sel].to_numpy(float), (d.loc[sel, "subtype_name"] == case).to_numpy(float))
            res[split] = (beta[1:], se[1:], int(sel.sum()))
        for i, var in enumerate(Xtr_all.columns):
            b, s, n = res["train"]
            bv, sv, nv = res["val"]
            out.append({"contrast": label, "predictor": var,
                        "OR_train": np.exp(b[i]), "CI_low": np.exp(b[i] - 1.96 * s[i]), "CI_high": np.exp(b[i] + 1.96 * s[i]),
                        "p_train": 2 * norm.sf(abs(b[i] / s[i])), "n_train": n,
                        "OR_val": np.exp(bv[i]), "p_val": 2 * norm.sf(abs(bv[i] / sv[i])), "n_val": nv})
    t = pd.DataFrame(out)
    t["replicated"] = (t["p_train"] < 0.05) & (t["p_val"] < 0.05) & (np.sign(np.log(t["OR_train"])) == np.sign(np.log(t["OR_val"])))
    return t


# ---------------------------------------------------------------- 3. latent class mixed model

def lcmm_stats(arr: dict, outcome_idx: list, max_visits=None):
    """Sufficient statistics per patient and outcome for X = [1, t, t^2] (t = years since entry),
    using only the first max_visits visits when given. Returns dict of arrays with leading dims (N, O)."""
    t_abs, Y, MU, PI = arr["tau"][..., 0].astype(float), arr["Y"].astype(float), arr["MU"], arr["PI"]
    N, T = PI.shape
    use = PI > 0
    if max_visits is not None:
        use = use & (np.arange(T)[None, :] < max_visits)
    X = np.stack([np.ones_like(t_abs), t_abs, t_abs ** 2], -1)                       # (N, T, 3)
    stats = {k: [] for k in ("n", "X1", "XX", "Xy", "y1", "yy")}
    for o in outcome_idx:
        w = (use & (MU[..., o] > 0)).astype(float)                                    # (N, T)
        y = Y[..., o] * w
        stats["n"].append(w.sum(1))
        stats["X1"].append(np.einsum("nt,nti->ni", w, X))
        stats["XX"].append(np.einsum("nt,nti,ntj->nij", w, X, X))
        stats["Xy"].append(np.einsum("nti,nt->ni", X, y))
        stats["y1"].append(y.sum(1))
        stats["yy"].append((y ** 2).sum(1))
    return {k: np.stack(v, 1) for k, v in stats.items()}                              # (N, O, ...)


def _class_loglik(st, beta, tau2, sig2):
    """Log-likelihood (N, J) summed over outcomes. beta (J, O, 3); tau2, sig2 (O,)."""
    n = st["n"][:, None, :]                                                           # (N, 1, O)
    g = tau2 / (sig2 + n * tau2)
    Xb = np.einsum("noi,joi->njo", st["Xy"], beta)
    bXXb = np.einsum("joi,noik,jok->njo", beta, st["XX"], beta)
    rr = st["yy"][:, None, :] - 2 * Xb + bXXb
    r1 = st["y1"][:, None, :] - np.einsum("noi,joi->njo", st["X1"], beta)
    quad = (rr - g * r1 ** 2) / sig2
    logdet = np.where(n > 0, (n - 1) * np.log(sig2) + np.log(sig2 + n * tau2), 0.0)
    ll = -0.5 * (n * LOG2PI + logdet + quad)
    return np.where(n > 0, ll, 0.0).sum(-1)


def _m_step_beta(st, w, tau2, sig2):
    n = st["n"]                                                                       # (N, O)
    g = tau2 / (sig2 + n * tau2)
    A = st["XX"] - g[..., None, None] * np.einsum("noi,noj->noij", st["X1"], st["X1"])
    b = st["Xy"] - g[..., None] * st["X1"] * st["y1"][..., None]
    A_c = np.einsum("nj,noik->joik", w, A) + 1e-8 * np.eye(3)
    b_c = np.einsum("nj,noi->joi", w, b)
    return np.linalg.solve(A_c, b_c[..., None])[..., 0]                               # (J, O, 3)


def fit_lcmm(st, J=3, starts=10, seed=0, max_iter=300, tol=1e-7):
    """EM for the latent class mixed model. Returns the best of `starts` random starts."""
    rng = np.random.default_rng(seed)
    N, O = st["n"].shape
    has = st["n"].sum(1) > 0
    best = None
    var0 = np.array([max((st["yy"][:, o].sum() / max(st["n"][:, o].sum(), 1))
                         - (st["y1"][:, o].sum() / max(st["n"][:, o].sum(), 1)) ** 2, 1e-2) for o in range(O)])
    for s in range(starts):
        w = rng.dirichlet(np.ones(J), N)
        tau2, sig2 = 0.5 * var0, 0.3 * var0
        prev = -np.inf
        for it in range(max_iter):
            pi = w[has].mean(0)
            beta = _m_step_beta(st, w, tau2, sig2)

            def negll(theta):
                ll = _class_loglik(st, beta, np.exp(theta[:O]), np.exp(theta[O:]))
                return -(w * ll).sum()
            res = minimize(negll, np.log(np.concatenate([tau2, sig2])), method="L-BFGS-B")
            tau2, sig2 = np.exp(res.x[:O]), np.exp(res.x[O:])
            logp = np.log(pi)[None] + _class_loglik(st, beta, tau2, sig2)
            total = logsumexp(logp, axis=1)
            loglik = total[has].sum()
            w = np.exp(logp - total[:, None])
            if loglik - prev < tol * abs(loglik):
                break
            prev = loglik
        if best is None or loglik > best["loglik"]:
            n_par = (J - 1) + J * O * 3 + 2 * O
            best = {"pi": pi, "beta": beta, "tau2": tau2, "sig2": sig2, "loglik": loglik, "iterations": it + 1,
                    "bic": -2 * loglik + n_par * np.log(has.sum()), "start": s}
    return best


def lcmm_posterior(fit, st):
    """Class posterior (N, J) given the observations summarized in st (prior only if a patient has none)."""
    logp = np.log(fit["pi"])[None] + _class_loglik(st, fit["beta"], fit["tau2"], fit["sig2"])
    return np.exp(logp - logsumexp(logp, axis=1, keepdims=True))


def match_to(reference, labels, J):
    """Relabel `labels` to maximize overlap with `reference` (Hungarian)."""
    overlap = np.zeros((J, J))
    np.add.at(overlap, (reference, labels), 1)
    r, c = linear_sum_assignment(-overlap)
    mapping = np.empty(J, int)
    mapping[c] = r
    return mapping[labels]


def online_lcmm(fit, arr, outcome_idx, T):
    """Posterior after each number of visits: (N, T, J)."""
    return np.stack([lcmm_posterior(fit, lcmm_stats(arr, outcome_idx, k)) for k in range(1, T + 1)], 1)


def agreement(a, b) -> float:
    return adjusted_rand_score(a, b)
