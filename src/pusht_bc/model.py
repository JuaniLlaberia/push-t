from __future__ import annotations

import math

import torch
from torch import nn

from .losses import bc_loss

class BCPolicy(nn.Module):
    """
    Deterministic BC policy: image features + pusher state -> normalized action(s).

    Checkpoints store self.head (every non-encoder parameter) and, only if it was trained,
    self.encoder; self.encoder is None when the inputs are cached (B, 512) features.
    """
    def __init__(
        self,
        encoder: nn.Module | None = None,
        feat_dim: int = 512,
        state_dim: int = 2,
        hidden_dim: int = 256,
        action_dim: int = 2,
        chunk_size: int | None = None,
    ):
        """
        Store the encoder and build the MLP head (feat_dim + state_dim) -> hidden -> hidden -> out_dim.

        Args:
            encoder: maps (B, 3, H, W) normalized images to (B, feat_dim), or None for cached features.
            feat_dim: encoder output size.
            state_dim: pusher state size.
            hidden_dim: width of the two hidden layers.
            action_dim: size of one action.
            chunk_size: None for one action per call, K for K actions per call (out_dim = K * action_dim).
        """
        super().__init__()

        self.encoder = encoder
        self.out_dim = action_dim if chunk_size is None else chunk_size * action_dim
        self.head = nn.Sequential(
            nn.Linear(in_features=feat_dim + state_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=self.out_dim)
        )
        self.chunk_size = chunk_size
        self.action_dim = action_dim

    def forward(self, obs_feat_or_image: torch.Tensor, state_norm: torch.Tensor) -> torch.Tensor:
        """
        Predict normalized action(s).

        Args:
            obs_feat_or_image: (B, 512) features if self.encoder is None, else (B, 3, H, W) normalized images.
            state_norm: (B, 2) normalized pusher state.
        Returns:
            (B, 2), or (B, K, 2) when chunk_size=K, in normalized action units.
        """
        if self.encoder is not None:
            x = self.encoder(obs_feat_or_image)
        else:
            x = obs_feat_or_image

        x = torch.cat([x, state_norm], dim=-1)
        x = self.head(x)

        if self.chunk_size is None:
            return x
        else:
            return x.reshape(x.shape[0], self.chunk_size, self.action_dim)

def time_embedding(t: torch.Tensor, dim: int = 32, max_freq: float = 1000.0) -> torch.Tensor:
    """
    Sinusoidal embedding of flow times in [0, 1] (no parameters).

    Args:
        t: (B,) times.
        dim: embedding size (even): dim / 2 frequencies, geometrically spaced from 1 to max_freq.
        max_freq: highest frequency.
    Returns:
        (B, dim) tensor [sin(t * f), cos(t * f)].
    """
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}")

    freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), dim // 2, device=t.device, dtype=t.dtype))
    angles = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

class FlowMatchingPolicy(nn.Module):
    """
    Flow-matching policy: image features + pusher state -> a sampled chunk of normalized actions.

    Convention: t = 0 is Gaussian noise x0, t = 1 is the action chunk x1, and x_t = (1 - t) x0 + t x1.
    The MLP self.head learns the velocity v(x_t, t, cond) of that straight path, x1 - x0; sampling
    integrates it from noise with flow_steps Euler steps. Same attribute convention as BCPolicy
    (self.encoder, self.head), so checkpoints store and load it the same way; the time embedding has
    no parameters.

    Args:
        encoder: maps (B, 3, H, W) normalized images to (B, feat_dim), or None for cached features.
        feat_dim: encoder output size.
        state_dim: pusher state size.
        hidden_dim: width of the two hidden layers.
        action_dim: size of one action.
        chunk_size: K, actions per chunk.
        time_dim: size of the time embedding.
        flow_steps: Euler steps when sampling.
    """
    def __init__(
        self,
        encoder: nn.Module | None = None,
        feat_dim: int = 512,
        state_dim: int = 2,
        hidden_dim: int = 256,
        action_dim: int = 2,
        chunk_size: int = 8,
        time_dim: int = 32,
        flow_steps: int = 10,
    ):
        super().__init__()

        self.encoder = encoder
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.time_dim = time_dim
        self.flow_steps = flow_steps
        chunk_dim = chunk_size * action_dim
        self.head = nn.Sequential(
            nn.Linear(in_features=chunk_dim + time_dim + feat_dim + state_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=hidden_dim),
            nn.ReLU(),
            nn.Linear(in_features=hidden_dim, out_features=chunk_dim)
        )

    def condition(self, obs_feat_or_image: torch.Tensor, state_norm: torch.Tensor) -> torch.Tensor:
        """
        Observation part of the velocity network's input.

        Args:
            obs_feat_or_image: (B, 512) features if self.encoder is None, else (B, 3, H, W) normalized images.
            state_norm: (B, 2) normalized pusher state.
        Returns:
            (B, feat_dim + state_dim).
        """
        if self.encoder is not None:
            x = self.encoder(obs_feat_or_image)
        else:
            x = obs_feat_or_image

        return torch.cat([x, state_norm], dim=-1)

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Predicted velocity at a point of the path.

        Args:
            x_t: (B, K, 2) noisy chunk.
            t: (B,) times in [0, 1].
            cond: (B, feat_dim + state_dim), from condition().
        Returns:
            (B, K, 2).
        """
        x = torch.cat([x_t.flatten(1), time_embedding(t, self.time_dim), cond], dim=-1)
        return self.head(x).reshape(x_t.shape)

    def flow_loss(
        self,
        obs_feat_or_image: torch.Tensor,
        state_norm: torch.Tensor,
        actions_norm: torch.Tensor,
        mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Flow-matching loss: MSE between the predicted velocity at a random (t, x0) and x1 - x0.

        Args:
            obs_feat_or_image: as in condition().
            state_norm: (B, 2) normalized pusher state.
            actions_norm: (B, K, 2) normalized action chunks (x1).
            mask: (B, K) bool, True = real target; None = all real.
            generator: CPU generator for t and x0 (e.g. a fixed seed for validation); None = global RNG.
        Returns:
            Scalar tensor, averaged over real (unmasked) elements.
        """
        x1 = actions_norm
        if generator is None:
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        else:
            x0 = torch.randn(x1.shape, generator=generator).to(x1)
            t = torch.rand(x1.shape[0], generator=generator).to(x1)

        x_t = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        cond = self.condition(obs_feat_or_image, state_norm)
        pred = self.velocity(x_t, t, cond)
        return bc_loss(pred, x1 - x0, mask=mask, kind="mse")

    def sample(
        self,
        obs_feat_or_image: torch.Tensor,
        state_norm: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Sample action chunks: encode the observation once, then integrate() from noise.

        Args:
            obs_feat_or_image: as in condition().
            state_norm: (B, 2) normalized pusher state.
            noise: (B, K, 2) starting point x0; None = standard Gaussian.
        Returns:
            (B, K, 2) in normalized action units.
        """
        return self.integrate(self.condition(obs_feat_or_image, state_norm), noise)

    def integrate(self, cond: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """
        Euler integration of the velocity from t = 0 (noise) to t = 1, in flow_steps steps.

        Only the MLP runs at every step, so several samples of one observation can share one
        encoder pass (repeat cond).

        Args:
            cond: (B, feat_dim + state_dim), from condition().
            noise: (B, K, 2) starting point x0; None = standard Gaussian.
        Returns:
            (B, K, 2) in normalized action units.
        """
        if noise is None:
            x = torch.randn(cond.shape[0], self.chunk_size, self.action_dim, device=cond.device, dtype=cond.dtype)
        else:
            x = noise.to(cond)

        dt = 1.0 / self.flow_steps
        for i in range(self.flow_steps):
            t = torch.full((x.shape[0],), i * dt, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, t, cond) * dt

        return x

    def forward(self, obs_feat_or_image: torch.Tensor, state_norm: torch.Tensor) -> torch.Tensor:
        """
        Sample one chunk per observation (same inference interface as BCPolicy).

        Args:
            obs_feat_or_image: as in condition().
            state_norm: (B, 2) normalized pusher state.
        Returns:
            (B, K, 2) in normalized action units.
        """
        return self.sample(obs_feat_or_image, state_norm)
