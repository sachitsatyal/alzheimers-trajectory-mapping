"""Piece 7a (coupled ABC version): the full model.

  visit encoder -> causal history -> posterior q(z_t | H_t), z = [z_S, z_A, z_B, z_C]
  -> coupled dynamics under every subtype across the gap -> domain decoders
  plus the subtype membership prior P(c | baseline visit).
"""

import torch
from torch import nn

from .decoders import DomainDecoders, last_observed
from .domain_encoder import DomainSeparatedEncoder
from .dynamics import CoupledDynamics
from .encoder import VisitEncoder
from .history import GaussianPosterior, HistoryEncoder
from .subtypes import SubtypeModel


class ABCModel(nn.Module):
    def __init__(self, meta: dict, cfg: dict):
        super().__init__()
        blocks = dict(cfg["latent_blocks"])
        cfg = {**cfg, "latent_dim": sum(blocks.values())}
        self.cfg, self.blocks = cfg, blocks
        d, dz, e = cfg["d"], cfg["latent_dim"], cfg["subtype_embedding_dim"]
        mode = cfg.get("dynamics", "ode")
        self.encoder_mode = cfg.get("encoder_mode", "shared")
        assert self.encoder_mode in ("shared", "domain_separated"), self.encoder_mode
        if self.encoder_mode == "domain_separated":
            # Phase 2: each latent block inferred only from its own domain's inputs (domain_encoder.py)
            self.encoder = DomainSeparatedEncoder(meta, cfg, blocks)
            self.history = None
            self.posterior = self.encoder.posterior_info  # exposes .deterministic (used by the loss)
        else:
            self.encoder = VisitEncoder(meta, cfg)
            self.history = HistoryEncoder(cfg)
            self.posterior = GaussianPosterior(d, dz, cfg.get("deterministic", False),
                                               cfg.get("posterior_logvar_init", -2.0))
        self.subtypes = SubtypeModel(d, cfg["n_subtypes"], e, cfg["membership_hidden"], cfg["dropout"])
        self.dynamics = CoupledDynamics(blocks, e, cfg["velocity_hidden"], cfg["n_subtypes"],
                                        cfg["ode_steps"], mode, cfg.get("coupling", True))
        # Without dynamics, the gap and the subtype must reach the decoder directly.
        extra = 1 + e if mode == "none" else 0
        self.decoders = DomainDecoders(meta, self.encoder.categories,
                                       {**cfg, "decoder_extra_dim": extra}, blocks)

    def forward(self, batch, n_samples: int, perturb=None):
        """perturb: optional function applied to the posterior samples z0 before the
        dynamics (used by diagnostics, e.g. shuffling one latent block across patients)."""
        if self.encoder_mode == "domain_separated":
            enc = self.encoder(batch, n_samples)
            h_tilde, mu, logvar, z0 = enc["h_tilde"], enc["mu"], enc["logvar"], enc["z0"]
        else:
            enc = self.encoder(batch)
            h_tilde = self.history(enc["h"], batch["PI"])
            mu, logvar, z0 = self.posterior(h_tilde, n_samples)
        if perturb is not None:
            z0 = perturb(z0)
        embeddings = self.subtypes.embedding.weight
        z_delta = self.dynamics(z0, batch["dt_next"], embeddings)
        extra = None
        if self.decoders.extra_dim:
            J, S, B, T, _ = z_delta.shape
            dt = batch["dt_next"][None, None, :, :, None].expand(J, S, B, T, 1)
            emb = embeddings[:, None, None, None, :].expand(J, S, B, T, embeddings.shape[-1])
            extra = torch.cat([dt, emb], dim=-1)
        anchor = last_observed(batch["Y"], batch["MU"], batch["tau"][..., 0]) if self.decoders.anchor else None
        dec = self.decoders(z_delta, enc["tokens"], h_tilde, extra, anchor)
        return {"h_tilde": h_tilde, "mu": mu, "logvar": logvar, "z0": z0, "z_delta": z_delta,
                "log_prior": self.subtypes.baseline_log_prior(h_tilde),
                "alpha_fuse": enc["alpha_fuse"], **dec}
