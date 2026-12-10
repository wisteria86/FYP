import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm, remove_weight_norm

from . import commons
from .attentions import Encoder as AttnEncoder, LayerNorm


class WN(nn.Module):
    """Non-causal WaveNet stack (posterior encoder and flow couplings)."""

    def __init__(self, hidden_channels, kernel_size, dilation_rate, n_layers,
                 gin_channels=0, p_dropout=0.0):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)
        if gin_channels:
            self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1))
        for i in range(n_layers):
            d = dilation_rate ** i
            pad = int((kernel_size * d - d) / 2)
            self.in_layers.append(weight_norm(nn.Conv1d(
                hidden_channels, 2 * hidden_channels, kernel_size, dilation=d, padding=pad)))
            out = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden_channels, out, 1)))

    def forward(self, x, x_mask, g=None):
        output = torch.zeros_like(x)
        n_ch = torch.IntTensor([self.hidden_channels])
        if g is not None:
            g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                o = i * 2 * self.hidden_channels
                g_l = g[:, o:o + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            acts = self.drop(commons.fused_add_tanh_sigmoid_multiply(x_in, g_l, n_ch))
            rs = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + rs[:, :self.hidden_channels, :]) * x_mask
                output = output + rs[:, self.hidden_channels:, :]
            else:
                output = output + rs
        return output * x_mask

    def remove_weight_norm(self):
        if hasattr(self, "cond_layer"):
            remove_weight_norm(self.cond_layer)
        for l in list(self.in_layers) + list(self.res_skip_layers):
            remove_weight_norm(l)


class Flip(nn.Module):
    def forward(self, x, *args, reverse=False, **kwargs):
        x = torch.flip(x, [1])
        if not reverse:
            return x, torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        return x


class ResidualCouplingTransformerLayer(nn.Module):
    """Mean-only affine coupling with a small transformer before the WaveNet
    (VITS2 'transformer flow'): gives the flow long-range context."""

    def __init__(self, channels, hidden_channels, kernel_size, dilation_rate,
                 n_layers, gin_channels=0, attn_heads=2, attn_layers=1):
        super().__init__()
        self.half = channels // 2
        self.pre = nn.Conv1d(self.half, hidden_channels, 1)
        self.pre_transformer = AttnEncoder(hidden_channels, hidden_channels * 2,
                                           n_heads=attn_heads, n_layers=attn_layers,
                                           kernel_size=3, p_dropout=0.1, window_size=None)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden_channels, self.half, 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(self, x, x_mask, g=None, reverse=False):
        x0, x1 = torch.split(x, [self.half] * 2, 1)
        h = self.pre(x0) * x_mask
        h = h + self.pre_transformer(h * x_mask, x_mask)
        h = self.enc(h, x_mask, g=g)
        m = self.post(h) * x_mask
        if not reverse:
            x1 = m + x1 * x_mask
            return torch.cat([x0, x1], 1), torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        x1 = (x1 - m) * x_mask
        return torch.cat([x0, x1], 1)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, intermediate_dim, layer_scale_init=None, gin_channels=0):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = (nn.Parameter(layer_scale_init * torch.ones(dim))
                      if layer_scale_init else None)

    def forward(self, x):
        res = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        if self.gamma is not None:
            x = self.gamma * x
        return res + x.transpose(1, 2)
