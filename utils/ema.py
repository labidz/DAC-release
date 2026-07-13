"""Exponential moving average feature bank.

Implements Eq. (6)-(7) of the DAC paper: a per-branch running average
embedding z_bar_b, updated during training and frozen at test time, used
to derive the EMA consistency cue C_b(x).
"""

import torch
import torch.nn as nn


class EMABank(nn.Module):
    """Tracks a running-average embedding and a distance-normalization
    constant for one branch.

    z_bar <- m * z_bar + (1 - m) * z_b(x)                        (Eq. 6)
    C_b(x) = 1 - || z_b(x) - z_bar ||_2 / tau_b                  (Eq. 7)

    tau_b is the 95th percentile of ||z_b(x) - z_bar||_2 observed during
    training (paper, Sec. 3.2.3). We track it with a reservoir of recent
    distances and recompute the percentile periodically rather than
    storing the full training-set distance distribution.
    """

    def __init__(self, embed_dim: int, momentum: float = 0.99,
                 percentile: float = 95.0, reservoir_size: int = 4096):
        super().__init__()
        self.momentum = momentum
        self.percentile = percentile

        self.register_buffer("z_bar", torch.zeros(embed_dim))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("tau", torch.tensor(1.0))  # avoid div-by-zero pre-warmup

        # Circular reservoir of recent per-sample distances, used to
        # estimate tau_b. Frozen once training ends (eval() stops updates).
        self.register_buffer("_reservoir", torch.zeros(reservoir_size))
        self.register_buffer("_reservoir_ptr", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_reservoir_full", torch.tensor(False))

    @torch.no_grad()
    def _push_distances(self, dist: torch.Tensor) -> None:
        n = dist.numel()
        cap = self._reservoir.numel()
        ptr = int(self._reservoir_ptr.item())
        if n >= cap:
            self._reservoir.copy_(dist[-cap:])
            self._reservoir_full.fill_(True)
            self._reservoir_ptr.fill_(0)
            return
        end = ptr + n
        if end <= cap:
            self._reservoir[ptr:end] = dist
        else:
            first = cap - ptr
            self._reservoir[ptr:] = dist[:first]
            self._reservoir[: end - cap] = dist[first:]
            self._reservoir_full.fill_(True)
        self._reservoir_ptr.fill_(end % cap)

    @torch.no_grad()
    def _refresh_tau(self) -> None:
        n_valid = self._reservoir.numel() if self._reservoir_full else int(self._reservoir_ptr.item())
        if n_valid < 32:
            return  # not enough samples yet to trust a percentile estimate
        valid = self._reservoir[:n_valid] if not self._reservoir_full else self._reservoir
        self.tau.fill_(torch.quantile(valid, self.percentile / 100.0).clamp_min(1e-6))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute the consistency cue C_b(x) for a batch of embeddings.

        Args:
            z: (B, embed_dim) branch embeddings, already detached/grad-safe
               for the EMA target use (the cue itself participates in the
               forward graph for the gate, but the EMA bank update below
               is always no_grad).
        Returns:
            C_b: (B,) consistency scores per Eq. (7), in (-inf, 1].
        """
        if not bool(self.initialized.item()):
            with torch.no_grad():
                self.z_bar.copy_(z.detach().mean(dim=0))
                self.initialized.fill_(True)

        dist = torch.norm(z - self.z_bar.unsqueeze(0), p=2, dim=1)
        c = 1.0 - dist / self.tau.clamp_min(1e-6)

        if self.training:
            with torch.no_grad():
                self.z_bar.mul_(self.momentum).add_(z.detach().mean(dim=0), alpha=1 - self.momentum)
                self._push_distances(dist.detach())
                self._refresh_tau()

        return c
