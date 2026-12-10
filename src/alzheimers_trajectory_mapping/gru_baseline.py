"""GRU baseline: a standard recurrent sequence model on the same visit tensors as our model.

What it shares with our model (so the comparison isolates the latent state, ODE and subtypes):
  inputs [values; masks; t_abs; dt] per visit + static embeddings; the same anchor (last observed value,
  presence, years since) and the same beta-binomial output parameterized as change from the anchor;
  trained on 1-, 2- and 3-visit-ahead targets (weights 1, 0.5, 0.5, as the multi-horizon model) and early
  stopped on validation loss.
What it lacks: latent state and its uncertainty, ODE dynamics, subtypes, category attention.
The GRU is causal by construction: the state at visit t has read visits 1..t only.
"""

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoders import beta_binomial_log_prob, last_observed
from .horizons import horizon_gap, horizon_targets


class GRUBaseline(nn.Module):
    def __init__(self, meta: dict, d=128, layers=2, dropout=0.2, head_hidden=128, kappa_min=0.01):
        super().__init__()
        p = len(meta["feature_columns"])
        self.outcomes = list(meta["outcomes"])
        K = len(self.outcomes)
        self.register_buffer("n", torch.tensor([float(meta["outcomes"][k]["n"]) for k in self.outcomes]))
        self.inp = nn.Sequential(nn.Linear(2 * p + 2, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        n_levels = [len(meta["static_levels"][c]) for c in meta["static_columns"]]
        self.static = nn.ModuleList(nn.Embedding(n + 1, d) for n in n_levels)
        for e in self.static:
            nn.init.normal_(e.weight, std=0.02)
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(d + 2 + 3 * K, head_hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, 2 * K))
        self.kappa_min = kappa_min

    def forward(self, batch, h: int):
        """Beta-binomial parameters (p, kappa), each (B, T, K), for visit t + h forecast at visit t."""
        tau = batch["tau"]
        e = self.inp(torch.cat([batch["X"], batch["M"], tau], dim=-1))
        if len(self.static):
            e = e + sum(table(batch["S"][:, i]) for i, table in enumerate(self.static)).unsqueeze(1)
        H, _ = self.gru(e)
        t_abs = tau[..., 0]
        gap = horizon_gap(t_abs, batch["PI"], h).unsqueeze(-1)
        value, has, age = last_observed(batch["Y"], batch["MU"], t_abs)
        frac = (value + 0.5) / (self.n + 1)
        o = self.head(torch.cat([H, gap, torch.log1p(gap), frac, has, age], dim=-1))
        K = len(self.outcomes)
        p = torch.sigmoid(has * torch.logit(frac) + o[..., :K])
        kappa = F.softplus(o[..., K:]) + self.kappa_min
        return p, kappa


def gru_loss(model, batch, horizons=(1, 2, 3), weights=(1.0, 0.5, 0.5)):
    """Weighted mean negative log-likelihood per observed target, over horizons."""
    total = 0.0
    for h, w in zip(horizons, weights):
        p, kappa = model(batch, h)
        y, mu, _ = horizon_targets(batch["Y"], batch["MU"], batch["PI"], h)
        ll = beta_binomial_log_prob(y.to(p.dtype), model.n, p, kappa) * mu
        total = total + w * (-ll.sum() / mu.sum().clamp_min(1.0))
    return total


def _batches(tensors, batch_size, generator=None):
    N = len(tensors["X"])
    order = torch.randperm(N, generator=generator) if generator is not None else torch.arange(N)
    for i in range(0, N, batch_size):
        idx = order[i:i + batch_size]
        yield {k: v[idx] for k, v in tensors.items()}


def train_gru(meta, train, val, device, seed=0, epochs=100, patience=10, lr=3e-4, weight_decay=1e-4,
              batch_size=32, horizons=(1, 2, 3), weights=(1.0, 0.5, 0.5), log=print):
    """Train with AdamW; keep the epoch with the lowest validation loss. Returns (model, history)."""
    torch.manual_seed(seed)
    model = GRUBaseline(meta).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, history = math.inf, None, 0, []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        tr = []
        for batch in _batches(train, batch_size, gen):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = gru_loss(model, batch, horizons, weights)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr.append(loss.item())
        model.eval()
        with torch.no_grad():
            va = [gru_loss(model, {k: v.to(device) for k, v in b.items()}, horizons, weights).item()
                  for b in _batches(val, 128)]
        v = float(np.mean(va))
        history.append({"epoch": epoch, "train": float(np.mean(tr)), "val": v})
        improved = v < best - 1e-4
        if improved:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        log(f"  GRU seed {seed} epoch {epoch:3d}  train {np.mean(tr):.4f}  val {v:.4f}"
            f"{'  *' if improved else ''}  ({time.time() - start:.1f}s)")
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history)


@torch.no_grad()
def gru_forecasts(model, tensors, device, horizons=(1, 2, 3), batch_size=128) -> pd.DataFrame:
    """Score every observed target h visits ahead (same positions as horizons.horizon_forecasts)."""
    from .evaluate import score_pmf
    model.eval()
    rows = []
    N = len(tensors["X"])
    for h in horizons:
        for start in range(0, N, batch_size):
            batch = {k: v[start:start + batch_size].to(device) for k, v in tensors.items()}
            p, kappa = model(batch, h)
            y_h, mu_h, _ = horizon_targets(batch["Y"], batch["MU"], batch["PI"], h)
            for k, name in enumerate(model.outcomes):
                sel = mu_h[..., k] > 0
                if not sel.any():
                    continue
                n = model.n[k]
                grid = torch.arange(int(n.item()) + 1, device=p.device, dtype=p.dtype)
                pmf = beta_binomial_log_prob(grid, n, p[..., k:k + 1], kappa[..., k:k + 1]).exp()[sel]
                pmf = pmf / pmf.sum(-1, keepdim=True)
                y = y_h[..., k][sel].long().cpu().numpy()
                s = score_pmf(pmf.cpu().numpy(), y)
                pos = sel.nonzero().cpu().numpy()
                rows.append(pd.DataFrame({"patient": pos[:, 0] + start, "t": pos[:, 1], "h": h, "outcome": name,
                                          "y": y, "crps": s["crps"], "abs_err": s["abs_err"],
                                          "covered": s["covered"]}))
    return pd.concat(rows, ignore_index=True)
