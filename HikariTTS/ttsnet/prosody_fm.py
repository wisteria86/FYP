"""Sampling prosody predictors trained with flow matching (rectified flow).

The deterministic duration and pitch predictors regress to the average, which flattens a
speaker's rhythm and melody. These predict a *distribution* instead: a small conv network
learns the velocity field that carries Gaussian noise to the real target, and at inference a
few Euler steps from a noise sample produce one plausible rhythm / contour.

  FMDurationPredictor: token level, target = log duration (frames) from MAS.
  FMPitchPredictor:    frame level, target = continuous log F0 (unvoiced gaps interpolated).
                       Voicing still comes from the deterministic PitchPredictor's uv head.

Both take detached inputs, so they never change the rest of the model. Targets are normalised
with per-model mean / std buffers, set from data before training.
"""
import math

import numpy as np
import torch
from torch import nn

from . import attentions


def t_embed(t, dim):
    """Sinusoidal embedding of flow time t in [0, 1]: [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * 1000.0 * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class VelocityNet(nn.Module):
    """v(x_t, t | cond): residual dilated convs over the sequence, time and speaker added."""

    def __init__(self, cond_channels, channels=256, n_layers=6, kernel_size=5, dilations=None,
                 p_dropout=0.1, gin_channels=0, extra_in=0):
        super().__init__()
        dilations = dilations or [1] * n_layers
        self.ch = channels
        self.pre = nn.Conv1d(cond_channels, channels, 1)
        self.x_in = nn.Conv1d(1 + extra_in, channels, 1)
        self.t_mlp = nn.Sequential(nn.Linear(channels, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel_size, dilation=d,
                                              padding=d * (kernel_size // 2)) for d in dilations])
        self.norms = nn.ModuleList([attentions.LayerNorm(channels) for _ in dilations])
        self.drop = nn.Dropout(p_dropout)
        self.proj = nn.Conv1d(channels, 1, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        if gin_channels:
            self.cond = nn.Conv1d(gin_channels, channels, 1)

    def forward(self, xt, t, c, mask, g=None):
        h = self.pre(c * mask) + self.x_in(xt * mask) + self.t_mlp(t_embed(t, self.ch))[:, :, None]
        if g is not None:
            h = h + self.cond(g)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(norm(torch.nn.functional.silu(conv(h * mask))))
        return self.proj(h * mask) * mask


class _FMPredictor(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mu", torch.zeros(()))
        self.register_buffer("sd", torch.ones(()))

    def fm_loss(self, c, target, mask, g=None, extra=None):
        """Rectified-flow loss. target [B, 1, T] in natural units; mask [B, 1, T]."""
        # Callers pass a detached text hidden state; only the word-context projection added to
        # it (if any) carries gradient, so it trains together with this predictor.
        c, g = c.float(), (g.detach().float() if g is not None else None)
        x1 = (target.float() - self.mu) / self.sd
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.size(0), device=x1.device)
        tt = t[:, None, None]
        xt = (1 - tt) * x0 + tt * x1
        if extra is not None:
            xt = torch.cat([xt, extra], 1)
        v = self.net(xt, t, c, mask, g)
        return (((v - (x1 - x0)) ** 2) * mask).sum() / mask.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, c, mask, g=None, temp=0.8, steps=8, extra=None):
        x = torch.randn(c.size(0), 1, c.size(2), device=c.device, dtype=c.dtype) * temp
        for i in range(steps):
            t = torch.full((c.size(0),), i / steps, device=c.device)
            xin = x if extra is None else torch.cat([x, extra.to(x.dtype)], 1)
            x = x + self.net(xin, t, c, mask, g).to(x.dtype) / steps
        return (x * self.sd + self.mu) * mask


class FMDurationPredictor(_FMPredictor):
    def __init__(self, in_channels, channels=256, gin_channels=0):
        # Tokens: wide receptive field so one syllable's length can depend on its neighbours.
        super().__init__(VelocityNet(in_channels, channels, kernel_size=3,
                                     dilations=[1, 2, 4, 1, 2, 4], gin_channels=gin_channels))


class FMPitchPredictor(_FMPredictor):
    def __init__(self, in_channels, channels=256, gin_channels=0):
        # Frames: ~1.6 s receptive field so a contour is coherent across a phrase. The
        # deterministic predictor's log F0 is given as an extra input: a baseline to vary from.
        super().__init__(VelocityNet(in_channels, channels, kernel_size=5,
                                     dilations=[1, 2, 4, 8, 1, 2, 4, 8], gin_channels=gin_channels,
                                     extra_in=1))


def interp_lf0(f0, lengths):
    """Continuous log F0 [B, T]: voiced frames as is, unvoiced gaps linearly interpolated
    (held flat at the ends). Rows with no voiced frames are 0."""
    out = torch.zeros_like(f0, dtype=torch.float32)
    f = f0.detach().float().cpu().numpy()
    for b in range(f.shape[0]):
        n = int(lengths[b]); row = f[b, :n]; v = np.nonzero(row > 0)[0]
        if len(v) == 0:
            continue
        out[b, :n] = torch.from_numpy(np.interp(np.arange(n), v, np.log(row[v])).astype(np.float32))
    return out.to(f0.device)


# ---------------- joint timing + pitch (one draw for both) ----------------

JP_K = 6  # pitch points per sound, evenly spaced across its frames


class JointVelocity(VelocityNet):
    """VelocityNet over tokens with a multi-channel state: [log duration, K log-F0 points]."""

    def __init__(self, cond_channels, x_dim, channels=320, gin_channels=0):
        super().__init__(cond_channels, channels, kernel_size=3, dilations=[1, 2, 4, 8, 1, 2, 4, 8],
                         gin_channels=gin_channels)
        self.x_in = nn.Conv1d(x_dim, channels, 1)
        self.proj = nn.Conv1d(channels, x_dim, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)


class JointProsody(nn.Module):
    """One flow-matching draw per token of (log duration, pitch shape across the token).

    Separate timing and pitch predictors each give a plausible answer, but not answers that fit
    each other: how long a sound is held and how its pitch moves inside it are one gesture. Here
    they are a single sample, so the rhythm and melody come out as one coherent shape.
    Voicing still comes from the deterministic PitchPredictor's uv head.
    """

    def __init__(self, in_channels, gin_channels=0, channels=320, K=JP_K, dur_weight=3.0):
        super().__init__()
        self.K = K
        self.net = JointVelocity(in_channels, 1 + K, channels, gin_channels)
        self.register_buffer("mu", torch.zeros(1 + K, 1))
        self.register_buffer("sd", torch.ones(1 + K, 1))
        w = torch.ones(1 + K, 1); w[0] = dur_weight  # one duration channel vs K pitch channels
        self.register_buffer("w", w / w.mean())

    @staticmethod
    def anchor_pos(w, K):
        """Frame positions of the K points inside each token: [B, Tx] durations -> [B, Tx, K]."""
        start = torch.cumsum(w, -1) - w
        k = (torch.arange(K, device=w.device, dtype=w.dtype) + 0.5) / K
        return start[..., None] + k * w[..., None] - 0.5

    @classmethod
    def anchors(cls, lf0, w, K):
        """Continuous log F0 [B, Ty] read at each token's K points -> [B, K, Tx]."""
        pos = cls.anchor_pos(w, K).clamp(min=0)
        T = lf0.size(1)
        pos = torch.minimum(pos, torch.full_like(pos, T - 1))
        lo = pos.floor().long(); hi = (lo + 1).clamp(max=T - 1); a = pos - lo
        flat = lambda i: torch.gather(lf0, 1, i.flatten(1)).view_as(i)
        return ((1 - a) * flat(lo) + a * flat(hi)).transpose(1, 2)

    @classmethod
    def frames(cls, anc, w, T, x_mask):
        """Token points [B, K, Tx] -> frame log F0 [B, T] by linear interpolation along time."""
        B, K, Tx = anc.shape
        pos = cls.anchor_pos(w, K)  # [B, Tx, K]
        keep = (x_mask[:, 0, :, None] > 0) & (w[..., None] > 0)
        out = torch.zeros(B, T, device=anc.device)
        t = torch.arange(T, device=anc.device, dtype=torch.float32)
        for b in range(B):
            p = pos[b][keep[b].expand(-1, K)].float(); v = anc[b].transpose(0, 1)[keep[b].expand(-1, K)].float()
            if p.numel() == 0:
                continue
            i = torch.searchsorted(p, t).clamp(1, p.numel() - 1) if p.numel() > 1 else torch.zeros_like(t, dtype=torch.long)
            if p.numel() == 1:
                out[b] = v[0]; continue
            p0, p1, v0, v1 = p[i - 1], p[i], v[i - 1], v[i]
            a = ((t - p0) / (p1 - p0).clamp(min=1e-4)).clamp(0, 1)
            out[b] = v0 + a * (v1 - v0)
        return out

    def target(self, logw, lf0, x_mask):
        """[B, 1+K, Tx] joint target from MAS log durations [B,1,Tx] and continuous log F0 [B,1,Ty]."""
        w = torch.exp(logw[:, 0]) * x_mask[:, 0]
        w = torch.round(w) * x_mask[:, 0]
        return torch.cat([logw, self.anchors(lf0[:, 0], w, self.K)], 1) * x_mask

    def fm_loss(self, c, target, mask, g=None):
        c, g = c.float(), (g.detach().float() if g is not None else None)
        x1 = (target.float() - self.mu) / self.sd
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.size(0), device=x1.device)
        tt = t[:, None, None]
        v = self.net((1 - tt) * x0 + tt * x1, t, c, mask, g)
        return ((((v - (x1 - x0)) ** 2) * self.w) * mask).sum() / (mask.sum() * x1.size(1)).clamp(min=1)

    @torch.no_grad()
    def sample(self, c, mask, g=None, temp=1.0, steps=32):
        x = torch.randn(c.size(0), 1 + self.K, c.size(2), device=c.device, dtype=c.dtype) * temp
        for i in range(steps):
            t = torch.full((c.size(0),), i / steps, device=c.device)
            x = x + self.net(x, t, c, mask, g).to(x.dtype) / steps
        return (x * self.sd + self.mu) * mask
