"""Step 1 of the paper plan: stronger baselines, scored on exactly the forecasts the model is scored on.

Forecast positions (same rule as horizons.horizon_targets): origin visit t, target visit t + h (h = 1..3),
both real visits, outcome k observed at t + h. Every baseline sees only information up to visit t.

  GBM  gradient boosting (scikit-learn HistGradientBoostingClassifier), one model per outcome and horizon:
       predicts the probability of every score value from the origin visit's inputs (missing = NaN),
       the last observed value, its age and recent slope of every outcome, time, gap and static covariates.
  LMM  linear mixed model per outcome (random intercept and slope in years since entry; fixed effects:
       intercept, time, age at entry, time x age at entry), fitted by maximum likelihood on training
       visits; forecast = Gaussian posterior predictive given the patient's observations up to t,
       discretized onto the score range.
  GRU  recurrent network (gru_baseline.py, PyTorch).

All of them return a probability for every score value, scored with evaluate.score_pmf
(CRPS, median absolute error, 90% interval coverage). This module needs only NumPy, SciPy, pandas and
scikit-learn.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


# ---------------------------------------------------------------- shared: positions and history features

def positions(arr: dict, h: int, k: int):
    """(b, t) of forecasts h visits ahead with outcome k observed at t + h; targets y and gaps (years)."""
    PI, MU, Y, t_abs = arr["PI"], arr["MU"], arr["Y"], arr["tau"][..., 0]
    T = PI.shape[1]
    if h >= T:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    fp = PI[:, :-h] * PI[:, h:]
    sel = (MU[:, h:, k] * fp) > 0
    b, t = np.nonzero(sel)
    return b, t, Y[b, t + h, k].astype(int), t_abs[b, t + h] - t_abs[b, t]


def history_features(arr: dict):
    """Per visit, from observations up to and including that visit (B, T, K):
    last observed value (NaN if none), years since it, slope (points/year) of the last two observations."""
    Y, MU, t_abs = arr["Y"].astype(float), arr["MU"], arr["tau"][..., 0]
    B, T, K = Y.shape
    value = np.full((B, T, K), np.nan)
    age = np.full((B, T, K), np.nan)
    slope = np.zeros((B, T, K))
    for k in range(K):
        for b in range(B):
            last_t = last_y = prev_t = prev_y = None
            for t in range(T):
                if MU[b, t, k] > 0:
                    prev_t, prev_y = last_t, last_y
                    last_t, last_y = t_abs[b, t], Y[b, t, k]
                if last_t is not None:
                    value[b, t, k], age[b, t, k] = last_y, t_abs[b, t] - last_t
                    if prev_t is not None and last_t > prev_t:
                        slope[b, t, k] = (last_y - prev_y) / (last_t - prev_t)
    return value, age, slope


def score_rows(pmf: np.ndarray, y: np.ndarray) -> dict:
    """Same metrics as evaluate.score_pmf (kept here so this module needs no PyTorch; a test checks they agree):
    CRPS, absolute error of the predictive median, 90% central-interval coverage."""
    cdf = np.cumsum(pmf, axis=1)
    quantile = lambda q: (cdf >= q - 1e-9).argmax(axis=1)
    median, lo, hi = quantile(0.5), quantile(0.05), quantile(0.95)
    step = (np.arange(pmf.shape[1])[None, :] >= y[:, None]).astype(float)
    return {"crps": ((cdf - step) ** 2).sum(1), "abs_err": np.abs(median - y),
            "covered": ((y >= lo) & (y <= hi)).astype(float)}


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    g = rows.groupby(["outcome", "h"])
    return pd.DataFrame({"forecasts": g.size(), "CRPS": g["crps"].mean(), "MAE": g["abs_err"].mean(),
                         "cover90": g["covered"].mean()}).reset_index()


# ---------------------------------------------------------------- gradient boosting

def gbm_features(arr: dict, hist: tuple, b, t, gap):
    """Inputs of visit t (missing -> NaN), last value / age / slope of every outcome, time, visit number,
    gap to the target, static covariates (last 5 columns; categorical)."""
    value, age, slope = hist
    X = np.where(arr["M"][b, t] > 0, arr["X"][b, t], np.nan)
    return np.column_stack([X, value[b, t], age[b, t], slope[b, t], arr["tau"][b, t, 0], t, gap,
                            arr["S"][b].astype(float)])


def gbm_forecasts(train: dict, target: dict, n_list: list, names: list, horizons=(1, 2, 3), seed=0,
                  max_iter=400, log=print) -> pd.DataFrame:
    """Fit one classifier per (outcome, horizon) on training positions; score every target position."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    hist_tr, hist_te = history_features(train), history_features(target)
    n_static = train["S"].shape[1]
    rows = []
    for h in horizons:
        for k, name in enumerate(names):
            b, t, y, gap = positions(train, h, k)
            Xtr = gbm_features(train, hist_tr, b, t, gap)
            cat = np.zeros(Xtr.shape[1], bool)
            cat[-n_static:] = True
            # early stopping on 15% of TRAINING patients (grouped, so one patient's visits never sit on both
            # sides); the validation split is not used to fit or stop the model
            rng = np.random.default_rng(seed + 100 * h + k)
            held = rng.random(len(train["PI"])) < 0.15
            fit_rows = ~held[b]
            stop_rows = held[b] & np.isin(y, np.unique(y[fit_rows]))
            clf = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=max_iter, max_leaf_nodes=15,
                                                 min_samples_leaf=40, l2_regularization=1.0,
                                                 categorical_features=cat, early_stopping=True,
                                                 n_iter_no_change=20, random_state=seed)
            clf.fit(Xtr[fit_rows], y[fit_rows], X_val=Xtr[stop_rows], y_val=y[stop_rows])
            bv, tv, yv, gv = positions(target, h, k)
            if len(yv) == 0:
                continue
            proba = clf.predict_proba(gbm_features(target, hist_te, bv, tv, gv))
            pmf = np.zeros((len(yv), n_list[k] + 1))
            pmf[:, clf.classes_] = proba
            pmf = 0.999 * pmf + 0.001 / (n_list[k] + 1)       # no score value gets exactly zero probability
            s = score_rows(pmf, yv)
            rows.append(pd.DataFrame({"patient": bv, "t": tv, "h": h, "outcome": name, "y": yv,
                                      "crps": s["crps"], "abs_err": s["abs_err"], "covered": s["covered"]}))
            log(f"  GBM h={h} {name}: {clf.n_iter_} iterations, {len(y)} training rows, CRPS {s['crps'].mean():.3f}")
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- linear mixed model (no extra dependency)

def _fixed(time, age0):
    return np.column_stack([np.ones_like(time), time, age0, time * age0])


def lmm_long(arr: dict, k: int, age_col):
    """Long table of observed visits for outcome k: patient, time, y, age at entry (standardized; 0 if none)."""
    MU, Y, t_abs, PI = arr["MU"], arr["Y"], arr["tau"][..., 0], arr["PI"]
    b, t = np.nonzero((MU[..., k] > 0) & (PI > 0))
    age0 = age_at_entry(arr, age_col)
    return b, t_abs[b, t], Y[b, t, k].astype(float), age0[b]


def age_at_entry(arr: dict, age_col):
    if age_col is None:
        return np.zeros(len(arr["X"]))
    return np.where(arr["M"][:, 0, age_col] > 0, arr["X"][:, 0, age_col], 0.0)


def _unpack(theta):
    """theta = (log sigma2, log L11, L21, log L22) -> sigma2, G (2x2 random-effects covariance)."""
    s2 = np.exp(theta[0])
    L = np.array([[np.exp(theta[1]), 0.0], [theta[2], np.exp(theta[3])]])
    return s2, L @ L.T


def _patient_stats(pid, time, y, Xf):
    """Sufficient statistics per patient for Z = [1, time]: Z'Z, Z'X, Z'y, X'X, X'y, y'y, n."""
    Z = np.column_stack([np.ones_like(time), time])
    P = pid.max() + 1

    def add(vals, shape):
        out = np.zeros((P,) + shape)
        np.add.at(out, pid, vals)
        return out

    ZZ = add(np.einsum("ni,nj->nij", Z, Z), (2, 2))
    ZX = add(np.einsum("ni,nj->nij", Z, Xf), (2, Xf.shape[1]))
    Zy = add(Z * y[:, None], (2,))
    XX = add(np.einsum("ni,nj->nij", Xf, Xf), (Xf.shape[1], Xf.shape[1]))
    Xy = add(Xf * y[:, None], (Xf.shape[1],))
    yy = add(y ** 2, ())
    n = np.bincount(pid, minlength=P).astype(float)
    keep = n > 0
    return [a[keep] for a in (ZZ, ZX, Zy, XX, Xy, yy, n)]


def _profile(theta, stats, return_beta=False):
    """Negative ML log-likelihood with beta profiled out (Woodbury form; vectorized over patients)."""
    ZZ, ZX, Zy, XX, Xy, yy, n = stats
    s2, G = _unpack(theta)
    Minv = np.linalg.inv(s2 * np.linalg.inv(G)[None] + ZZ)                       # (P, 2, 2)
    XVX = (XX - np.einsum("pai,pab,pbj->pij", ZX, Minv, ZX)) / s2
    XVy = (Xy - np.einsum("pai,pab,pb->pi", ZX, Minv, Zy)) / s2
    yVy = (yy - np.einsum("pa,pab,pb->p", Zy, Minv, Zy)) / s2
    A, c = XVX.sum(0), XVy.sum(0)
    beta = np.linalg.solve(A, c)
    quad = yVy.sum() - 2 * beta @ c + beta @ A @ beta
    logdet = ((n - 2) * np.log(s2)).sum() + len(n) * np.linalg.slogdet(G)[1] - np.linalg.slogdet(Minv)[1].sum()
    nll = 0.5 * (logdet + quad)
    return (nll, beta) if return_beta else nll


def fit_lmm(pid, time, y, age0):
    """ML fit of y = X beta + Z b + e, b ~ N(0, G), e ~ N(0, sigma2). Returns beta, G, sigma2."""
    pid = np.unique(pid, return_inverse=True)[1]
    stats = _patient_stats(pid, time, y, _fixed(time, age0))
    v = y.var()
    theta0 = np.array([np.log(0.3 * v), 0.5 * np.log(0.6 * v), 0.0, 0.5 * np.log(0.05 * v + 1e-3)])
    res = minimize(_profile, theta0, args=(stats,), method="L-BFGS-B")
    _, beta = _profile(res.x, stats, return_beta=True)
    s2, G = _unpack(res.x)
    return {"beta": beta, "G": G, "sigma2": s2, "converged": bool(res.success), "nll": float(res.fun)}


def lmm_predict(fit, obs_time, obs_y, age0, time_star):
    """Posterior predictive mean and variance at time_star given one patient's observations."""
    beta, G, s2 = fit["beta"], fit["G"], fit["sigma2"]
    z = np.array([1.0, time_star])
    mean = _fixed(np.array([time_star]), np.array([age0]))[0] @ beta
    if len(obs_time) == 0:
        return mean, z @ G @ z + s2
    Z = np.column_stack([np.ones_like(obs_time), obs_time])
    r = obs_y - _fixed(obs_time, np.full_like(obs_time, age0)) @ beta
    C = np.linalg.inv(np.linalg.inv(G) + Z.T @ Z / s2)            # posterior covariance of b
    bhat = C @ Z.T @ r / s2
    return mean + z @ bhat, z @ C @ z + s2


def discretize_normal(mean, var, n):
    """Probability of each integer 0..n under N(mean, var): mass in [y - 0.5, y + 0.5], tails to the ends."""
    edges = np.arange(n) + 0.5
    cdf = norm.cdf((edges[None, :] - np.asarray(mean)[:, None]) / np.sqrt(np.asarray(var))[:, None])
    cdf = np.concatenate([np.zeros((len(cdf), 1)), cdf, np.ones((len(cdf), 1))], axis=1)
    pmf = np.diff(cdf, axis=1)
    pmf = 0.999 * pmf + 0.001 / (n + 1)
    return pmf / pmf.sum(1, keepdims=True)


def lmm_forecasts(train: dict, target: dict, n_list: list, names: list, age_col, horizons=(1, 2, 3),
                  log=print) -> pd.DataFrame:
    t_abs = target["tau"][..., 0]
    age0 = age_at_entry(target, age_col)
    rows = []
    for k, name in enumerate(names):
        fit = fit_lmm(*lmm_long(train, k, age_col))
        log(f"  LMM {name}: sigma {np.sqrt(fit['sigma2']):.2f}, random-intercept sd {np.sqrt(fit['G'][0, 0]):.2f}, "
            f"random-slope sd {np.sqrt(fit['G'][1, 1]):.2f}/yr, converged {fit['converged']}")
        for h in horizons:
            b, t, y, _ = positions(target, h, k)
            if len(y) == 0:
                continue
            mean, var = np.zeros(len(y)), np.zeros(len(y))
            for i, (bi, ti) in enumerate(zip(b, t)):
                seen = target["MU"][bi, :ti + 1, k] > 0
                mean[i], var[i] = lmm_predict(fit, t_abs[bi, :ti + 1][seen], target["Y"][bi, :ti + 1, k][seen].astype(float),
                                              age0[bi], t_abs[bi, ti + h])
            s = score_rows(discretize_normal(mean, var, n_list[k]), y)
            rows.append(pd.DataFrame({"patient": b, "t": t, "h": h, "outcome": name, "y": y,
                                      "crps": s["crps"], "abs_err": s["abs_err"], "covered": s["covered"]}))
    return pd.concat(rows, ignore_index=True)


def find_age_column(meta: dict):
    cols = [c.upper() for c in meta["feature_columns"]]
    for want in ("AGE", "A1_AGE"):
        if want in cols:
            return cols.index(want)
    return None
