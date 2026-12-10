"""Phase 3: multi-year forecasts from a trained model (pre-specified in PROJECT_LOG D32).

Horizon h = forecast the visit h steps after the origin visit t, using ONLY what is known at t:
  - latent state z_t from the causal encoder (visits <= t),
  - the ODE integrated once over the whole gap  t_abs[t+h] - t_abs[t]  (RK4 steps scaled by h),
  - decoders with the origin visit's context tokens and the last observed scores up to t (anchor),
  - subtype weights = online posterior from transitions before t (same as one-step forecasts).
Visits t+1 .. t+h-1 are never read. h = 1 reproduces evaluate.model_pmfs exactly.

Baselines per horizon, on the same forecasts:
  LOCF        last observed value up to t (MAE)
  trend       last value + slope of the last two observed values x gap, clipped (MAE)
  LOCF-prob   last value + empirical change distribution of TRAINING pairs at the same
              horizon (t -> t+h), clipped (CRPS, coverage)
"""

import math
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

from .abc_groups import grouped_permutation, permute_columns, split_tensors
from .decoders import beta_binomial_log_prob
from .diagnostics import DOMAIN_INPUT_VARIANTS, domain_history_columns
from .evaluate import last_observed_np, load_run, locf_pmf, score_pmf
from .loss import next_visit_targets
from .subtypes import SubtypeModel


def horizon_targets(Y, MU, PI, h: int):
    """Targets at position t are visit t+h: Y_h, MU_h (B, T, K), mask fp_h (B, T)."""
    shift = lambda x: torch.cat([x[:, h:], torch.zeros_like(x[:, :h])], dim=1)
    fp = PI * shift(PI)
    return shift(Y), shift(MU) * fp.unsqueeze(-1), fp


def horizon_gap(t_abs, PI, h: int):
    """Years from visit t to visit t+h (0 where t+h does not exist): (B, T)."""
    shift = lambda x: torch.cat([x[:, h:], torch.zeros_like(x[:, :h])], dim=1)
    return (shift(t_abs) - t_abs) * PI * shift(PI)


@contextmanager
def ode_steps(model, factor: int):
    old = model.dynamics.steps
    model.dynamics.steps = old * factor
    try:
        yield
    finally:
        model.dynamics.steps = old


def horizon_forward(model, batch, n_samples, h: int):
    """Model output for forecasts h visits ahead (with gradients; used in training)."""
    b = dict(batch, dt_next=horizon_gap(batch["tau"][..., 0], batch["PI"], h))
    with ode_steps(model, h):
        return model(b, n_samples)


def horizon_nll(model, batch, out_h, resp, h: int):
    """Multi-horizon training term (D34): mean negative log-likelihood of visit t+h forecast at t,
    mixed over subtypes with the patient's (detached) responsibilities from the one-step objective.
    Returns (loss, number of horizon positions)."""
    y_h, mu_h, fp_h = horizon_targets(batch["Y"], batch["MU"], batch["PI"], h)
    ll = model.decoders.log_likelihood(y_h, out_h["p"], out_h["kappa"]) * mu_h   # (J, S, B, T, K)
    per = ll.mean(1).sum(-1).permute(1, 2, 0)                                      # (B, T, J)
    mixed = torch.logsumexp(per + resp.clamp_min(1e-12).log()[:, None, :], dim=-1)  # (B, T)
    n = fp_h.sum().clamp_min(1.0)
    return -(mixed * fp_h).sum() / n, n


@torch.no_grad()
def model_pmfs_h(model, batch, n_samples, h: int, perturb=None):
    """Predictive distribution for visit t+h made at visit t: list of (B, T, n_k+1),
    targets Y_h, MU_h. Subtype weights from the one-step transitions before t."""
    out1 = model(batch, n_samples, perturb)
    y1, mu1, _ = next_visit_targets(batch)
    ll = model.decoders.log_likelihood(y1, out1["p"], out1["kappa"]) * mu1
    transition = ll.mean(1).sum(-1).permute(1, 2, 0)
    log_w = SubtypeModel.online_posterior(out1["log_prior"], transition).clamp_min(1e-12).log()
    log_w = log_w.permute(2, 0, 1).unsqueeze(-1)
    if h == 1:
        out = out1
    else:
        b = dict(batch, dt_next=horizon_gap(batch["tau"][..., 0], batch["PI"], h))
        with ode_steps(model, h):
            out = model(b, n_samples, perturb)
    y_h, mu_h, _ = horizon_targets(batch["Y"], batch["MU"], batch["PI"], h)
    pmfs = []
    for k in range(len(model.decoders.outcomes)):
        n = model.decoders.n[k]
        grid = torch.arange(int(n.item()) + 1, device=n.device, dtype=out["p"].dtype)
        lp = beta_binomial_log_prob(grid, n, out["p"][..., k:k + 1], out["kappa"][..., k:k + 1])
        lp = torch.logsumexp(lp, dim=1) - math.log(lp.shape[1])
        lp = torch.logsumexp(lp + log_w, dim=0)
        pmfs.append(lp.exp())
    return pmfs, y_h, mu_h


def last_two_trend(Y, MU, t_abs):
    """Per position: last observed value up to t, and slope (points/year) from the last two
    observed values up to t (0 if fewer than two). numpy (B, T, K)."""
    B, T, K = Y.shape
    value = np.zeros((B, T, K)); slope = np.zeros((B, T, K)); when = np.zeros((B, T, K))
    has = np.zeros((B, T, K), bool)
    for k in range(K):
        for b in range(B):
            obs = []
            for t in range(T):
                if MU[b, t, k] > 0:
                    obs.append((t_abs[b, t], Y[b, t, k]))
                if obs:
                    has[b, t, k] = True
                    value[b, t, k], when[b, t, k] = obs[-1][1], obs[-1][0]
                if len(obs) >= 2 and obs[-1][0] > obs[-2][0]:
                    slope[b, t, k] = (obs[-1][1] - obs[-2][1]) / (obs[-1][0] - obs[-2][0])
    return value, has, slope, when


def change_distributions_h(train: dict, n: list, h: int) -> tuple:
    """Empirical change (visit t+h - last observed up to t) per outcome, and the marginal of
    visit t+h scores, from training pairs at horizon h (add-half smoothing)."""
    value, has = last_observed_np(train["Y"], train["MU"])
    PI = train["PI"]
    fp = PI[:, :-h] * PI[:, h:]
    deltas, marginals = [], []
    for k, nk in enumerate(n):
        target = (train["MU"][:, h:, k] * fp) > 0
        y = train["Y"][:, h:, k][target]
        both = target & has[:, :-h, k]
        d = (train["Y"][:, h:, k] - value[:, :-h, k])[both]
        counts = np.bincount(d + nk, minlength=2 * nk + 1).astype(float) + 0.5
        deltas.append(counts / counts.sum())
        m = np.bincount(y, minlength=nk + 1).astype(float) + 0.5
        marginals.append(m / m.sum())
    return deltas, marginals


@torch.no_grad()
def horizon_forecasts(model, tensors, device, horizons=(1, 2, 3), n_samples=32, batch_size=64, seed=0,
                      keep_pmf=False) -> pd.DataFrame:
    """One row per (horizon, observed target): patient, t, h, outcome, gap, crps, abs_err,
    covered; with keep_pmf also anchor/has/slope/when for baselines (numpy)."""
    names = model.decoders.outcomes
    N = len(tensors["X"])
    rows = []
    for h in horizons:
        torch.manual_seed(seed)  # same posterior noise across compared settings
        for start in range(0, N, batch_size):
            batch = {k: v[start:start + batch_size].to(device) for k, v in tensors.items()}
            pmfs, y_h, mu_h = model_pmfs_h(model, batch, n_samples, h)
            gap = horizon_gap(batch["tau"][..., 0], batch["PI"], h)
            if keep_pmf:
                val, has, slope, when = last_two_trend(batch["Y"].cpu().numpy(), batch["MU"].cpu().numpy(),
                                                       batch["tau"][..., 0].cpu().numpy())
            for k, name in enumerate(names):
                sel = mu_h[..., k] > 0
                if not sel.any():
                    continue
                pos = sel.nonzero().cpu().numpy()
                y = y_h[..., k][sel].long().cpu().numpy()
                s = score_pmf(pmfs[k][sel].cpu().numpy(), y)
                row = {"patient": pos[:, 0] + start, "t": pos[:, 1], "h": h, "outcome": name,
                       "gap": gap[sel].cpu().numpy(), "y": y, "crps": s["crps"], "abs_err": s["abs_err"],
                       "covered": s["covered"]}
                if keep_pmf:
                    b, t = pos[:, 0], pos[:, 1]
                    row.update(anchor=val[b, t, k], has=has[b, t, k], slope=slope[b, t, k],
                               years_since_last=batch["tau"][..., 0].cpu().numpy()[b, t] - when[b, t, k])
                rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True)


def score_baselines(df: pd.DataFrame, train: dict, meta: dict) -> pd.DataFrame:
    """Adds LOCF / trend absolute errors and LOCF-prob CRPS/coverage to horizon_forecasts rows."""
    names = list(meta["outcomes"])
    n = [int(meta["outcomes"][k]["n"]) for k in names]
    out = []
    for (h, name), sub in df.groupby(["h", "outcome"]):
        k = names.index(name)
        deltas, marginals = change_distributions_h(train, n, int(h))
        anchor, has = sub["anchor"].to_numpy().astype(int), sub["has"].to_numpy().astype(bool)
        y = sub["y"].to_numpy()
        base = score_pmf(locf_pmf(anchor, has, deltas[k], marginals[k], n[k]), y)
        fallback = int(np.searchsorted(np.cumsum(marginals[k]), 0.5))
        locf = np.where(has, anchor, fallback)
        horizon_years = sub["gap"].to_numpy() + sub["years_since_last"].to_numpy()
        trend = np.clip(np.round(locf + sub["slope"].to_numpy() * horizon_years), 0, n[k])
        out.append(sub.assign(base_crps=base["crps"], base_covered=base["covered"],
                              locf_err=np.abs(locf - y), trend_err=np.abs(trend - y)))
    return pd.concat(out).sort_index()


def summarize_horizons(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["outcome", "h"])
    t = pd.DataFrame({"forecasts": g.size(), "gap_median": g["gap"].median(),
                      "CRPS_model": g["crps"].mean(), "CRPS_LOCFprob": g["base_crps"].mean(),
                      "MAE_model": g["abs_err"].mean(), "MAE_LOCF": g["locf_err"].mean(),
                      "MAE_trend": g["trend_err"].mean(),
                      "cover90_model": g["covered"].mean(), "cover90_LOCFprob": g["base_covered"].mean()})
    t["CRPS_gain_%"] = (1 - t["CRPS_model"] / t["CRPS_LOCFprob"]) * 100
    return t.reset_index()


def abc_map_horizons(run_dir, split, dx_of_patid: dict, horizons=(1, 2, 3), repeats=5, variant="no_cdr",
                     n_samples=32, device=None) -> pd.DataFrame:
    """Diagnosis-matched scramble test per horizon: one domain's history inputs swapped
    (whole visit sequence, one partner per patient), every horizon re-scored.
    Long table: repeat, history, h, outcome, intact_crps, scr_crps, forecasts."""
    model, cfg, meta, device = load_run(run_dir, device)
    tensors, patid = split_tensors(cfg["data"]["processed_dir"], split)
    columns, _ = domain_history_columns(meta, DOMAIN_INPUT_VARIANTS[variant])
    dx = np.array([dx_of_patid.get(p, "unknown") for p in patid])
    intact = horizon_forecasts(model, tensors, device, horizons, n_samples)
    rows = []
    for r in range(repeats):
        perm = grouped_permutation(dx, np.random.default_rng(1000 + r))
        for D, idx in columns.items():
            scr = horizon_forecasts(model, permute_columns(tensors, idx, perm), device, horizons, n_samples)
            m = intact.assign(scr=scr["crps"].to_numpy()).groupby(["h", "outcome"])
            agg = m[["crps", "scr"]].mean().rename(columns={"crps": "intact_crps", "scr": "scr_crps"})
            rows.append(agg.assign(forecasts=m.size(), repeat=r, history=D).reset_index())
    out = pd.concat(rows, ignore_index=True)
    out["pct"] = (out["scr_crps"] / out["intact_crps"] - 1) * 100
    out["abs_change"] = out["scr_crps"] - out["intact_crps"]
    return out
