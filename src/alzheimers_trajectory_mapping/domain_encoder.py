"""Phase 2: domain-separated encoder (config: model.encoder_mode = "domain_separated").

Why: with one shared encoder, every latent block is inferred from ALL inputs, so a
patient's cognitive history can enter the function block directly and the coupling W in
the dynamics is never needed (it learned ~0). Here each block sees only its own inputs:

  S (shared context)  demographic, clinical, biomarker, genomic, social, caregiver tokens
                      + static embeddings + time  -> shared-width causal transformer
  A (function)        function history inputs only (past PSMS/IADL, independence, CDR boxes)
  B (behavior)        behavior history inputs only (past NPI-Q, GDS)
  C (cognition)       cognition history inputs only (past MMSE, CDR boxes, neuropsych tests)

Each domain stream: [values; masks] -> linear -> LayerNorm (+ Time2Vec) -> its own small
causal transformer -> its own Gaussian posterior for its block. Unassigned ABC-history
inputs (CDR global, literacy) are not used, because the context block S drives every
domain and must not carry domain scores.

Consequence: the only routes by which one domain's history can change another domain's
forecast are (1) the coupling W_{D<-D'}(c) in the dynamics, which is therefore the
model's own ABC map, and (2) the patient-level subtype (3 categories), whose membership
is read from a summary of all streams at visit 1. Decoders still attend over the visit's
context tokens (no ABC history) and use their own anchor.
"""

from types import SimpleNamespace

import torch
from torch import nn

from .domains import DOMAIN_INPUT_VARIANTS, domain_history_columns
from .dynamics import SHARED
from .encoder import Time2Vec, VisitEncoder
from .history import GaussianPosterior, HistoryEncoder


class DomainSeparatedEncoder(nn.Module):
    def __init__(self, meta: dict, cfg: dict, blocks: dict):
        super().__init__()
        d = cfg["d"]
        dd = cfg.get("domain_d", 64)
        self.block_names = list(blocks)
        assert self.block_names[0] == SHARED, "first latent block must be S"
        self.domains = self.block_names[1:]
        variant = cfg.get("domain_input_variant", "main")
        assigned, self.unassigned = domain_history_columns(meta, DOMAIN_INPUT_VARIANTS[variant])
        for D in self.domains:
            assert assigned.get(D), f"no input columns found for domain {D}"
        self.columns = {D: [meta["feature_columns"][i] for i in assigned[D]] for D in self.domains}
        self.use_masks = cfg.get("use_masks", True)
        deterministic = cfg.get("deterministic", False)
        logvar_init = cfg.get("posterior_logvar_init", -2.0)

        # S: the existing visit encoder over the context categories only.
        dropped = set(cfg.get("drop_categories", [])) | {"ABC_HISTORY"}
        self.context = VisitEncoder(meta, {**cfg, "drop_categories": sorted(dropped)})
        self.categories = self.context.categories
        self.context_history = HistoryEncoder(cfg)
        self.posteriors = nn.ModuleDict({SHARED: GaussianPosterior(d, blocks[SHARED], deterministic, logvar_init)})

        # A, B, C: one small stream each.
        domain_cfg = {**cfg, "d": dd, "encoder_layers": cfg.get("domain_layers", 2),
                      "encoder_heads": cfg.get("domain_heads", 4), "encoder_ff": cfg.get("domain_ff", 2 * dd)}
        self.inputs, self.norms, self.times, self.histories = (nn.ModuleDict() for _ in range(4))
        for D in self.domains:
            idx = torch.tensor(assigned[D], dtype=torch.long)
            self.register_buffer(f"idx_{D}", idx)
            width = len(idx) * (2 if self.use_masks else 1)
            self.inputs[D] = nn.Linear(width, dd)
            self.norms[D] = nn.LayerNorm(dd)
            if cfg.get("use_time2vec", True):
                self.times[D] = Time2Vec(2, cfg["time2vec_k"], dd)
            self.histories[D] = HistoryEncoder(domain_cfg)
            self.posteriors[D] = GaussianPosterior(dd, blocks[D], deterministic, logvar_init)
        self.dropout = nn.Dropout(cfg["dropout"])
        # Patient summary (all streams) for the subtype membership network, width d.
        self.summary = nn.Linear(d + len(self.domains) * dd, d)
        self.posterior_info = SimpleNamespace(deterministic=deterministic)

    def stream(self, batch, D):
        """Domain D's inputs only -> h~_D (B, T, dd)."""
        idx = getattr(self, f"idx_{D}")
        x = batch["X"].index_select(-1, idx)
        inp = torch.cat([x, batch["M"].index_select(-1, idx)], dim=-1) if self.use_masks else x
        h = self.norms[D](self.inputs[D](inp))
        if D in self.times:
            h = h + self.times[D](batch["tau"])
        return self.histories[D](self.dropout(h), batch["PI"])

    def forward(self, batch, n_samples: int) -> dict:
        ctx = self.context(batch)
        h_S = self.context_history(ctx["h"], batch["PI"])
        summaries = [h_S]
        mus, logvars, zs = [], [], []
        mu, lv, z = self.posteriors[SHARED](h_S, n_samples)
        mus.append(mu), logvars.append(lv), zs.append(z)
        for D in self.domains:
            h_D = self.stream(batch, D)
            summaries.append(h_D)
            mu, lv, z = self.posteriors[D](h_D, n_samples)
            mus.append(mu), logvars.append(lv), zs.append(z)
        return {"h_tilde": self.summary(torch.cat(summaries, dim=-1)),
                "mu": torch.cat(mus, dim=-1), "logvar": torch.cat(logvars, dim=-1), "z0": torch.cat(zs, dim=-1),
                "tokens": ctx["tokens"], "alpha_fuse": ctx["alpha_fuse"]}
