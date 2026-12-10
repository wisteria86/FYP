"""Frame-level flow-matching feature generator (Matcha-TTS idea, residual form).

The VITS prior gives each phoneme one Gaussian over all its frames, so after the inverse flow
the decoder sees a blurred, averaged version of each sound: words get hard to recognise. This
module adds the missing within-sound detail. It starts from that blurred estimate z_hat
(prior mean through the inverse flow, no noise) and learns, frame by frame, the residual to the
posterior latent of the real recording (the decoder's own input space):

    r = (z_real - z_hat) / sd        x0 ~ N(0, temp^2)  ->  x1 = r   (rectified flow)
    z = z_hat + sd * x(1)

Conditioning: z_hat, the duration-expanded text hidden state, log F0 + voicing, speaker.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import attentions
from .prosody_fm import t_embed
LF0_CENTER = 5.0  # same as models.LF0_CENTER (not imported: models imports this module)


class AcousticVelocity(nn.Module):
    def __init__(self, z_ch, h_ch, ch=320, dilations=(1, 2, 4, 8, 1, 2, 4, 8), kernel_size=5,
                 gin_channels=0, p_dropout=0.05):
        super().__init__()
        self.ch = ch
        self.x_in = nn.Conv1d(z_ch, ch, 1)
        self.zh_in = nn.Conv1d(z_ch, ch, 1)
        self.h_in = nn.Conv1d(h_ch, ch, 1)
        self.f0_in = nn.Conv1d(2, ch, 1)
        self.t_mlp = nn.Sequential(nn.Linear(ch, ch), nn.SiLU(), nn.Linear(ch, ch))
        self.convs = nn.ModuleList([nn.Conv1d(ch, ch, kernel_size, dilation=d, padding=d * (kernel_size // 2))
                                    for d in dilations])
        self.norms = nn.ModuleList([attentions.LayerNorm(ch) for _ in dilations])
        # per-layer time/speaker modulation (FiLM): the job differs a lot along the flow path
        self.film = nn.ModuleList([nn.Linear(ch, 2 * ch) for _ in dilations])
        self.drop = nn.Dropout(p_dropout)
        self.proj = nn.Conv1d(ch, z_ch, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        if gin_channels:
            self.cond = nn.Linear(gin_channels, ch)

    def forward(self, xt, t, z_hat, h, f0feat, mask, g=None):
        e = self.t_mlp(t_embed(t, self.ch))
        if g is not None:
            e = e + self.cond(g.squeeze(-1))
        x = (self.x_in(xt) + self.zh_in(z_hat) + self.h_in(h) + self.f0_in(f0feat)) * mask
        for conv, norm, film in zip(self.convs, self.norms, self.film):
            sc, sh = film(F.silu(e)).chunk(2, -1)
            y = norm(F.silu(conv(x * mask)))
            x = x + self.drop(y * (1 + sc[:, :, None]) + sh[:, :, None])
        return self.proj(x * mask) * mask


class FMAcoustic(nn.Module):
    def __init__(self, z_ch, h_ch, gin_channels=0, ch=320):
        super().__init__()
        self.net = AcousticVelocity(z_ch, h_ch, ch, gin_channels=gin_channels)
        self.register_buffer("sd", torch.ones(()))  # scale of the residual, set from data

    @staticmethod
    def f0feat(f0):
        v = (f0 > 0).float()
        lf0 = torch.where(f0 > 0, torch.log(f0.clamp(min=1.0)) - LF0_CENTER, torch.zeros_like(f0))
        return torch.stack([lf0, v], 1)

    def fm_loss(self, z_real, z_hat, h, f0, mask, g=None):
        x1 = (z_real - z_hat) / self.sd
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.size(0), device=x1.device)
        tt = t[:, None, None]
        xt = (1 - tt) * x0 + tt * x1
        v = self.net(xt, t, z_hat, h, self.f0feat(f0), mask, g)
        return (((v - (x1 - x0)) ** 2) * mask).sum() / (mask.sum() * x1.size(1)).clamp(min=1)

    @torch.no_grad()
    def sample(self, z_hat, h, f0, mask, g=None, temp=0.667, steps=8):
        ff = self.f0feat(f0)
        x = torch.randn_like(z_hat) * temp
        for i in range(steps):
            t = torch.full((z_hat.size(0),), i / steps, device=z_hat.device)
            x = x + self.net(x, t, z_hat, h, ff, mask, g) / steps
        return (z_hat + self.sd * x) * mask
