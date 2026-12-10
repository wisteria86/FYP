import math
import torch
from torch.nn import functional as F


def init_weights(m, mean=0.0, std=0.01):
    if m.__class__.__name__.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


def sequence_mask(length, max_length=None):
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def generate_path(duration, mask):
    """duration: [b, 1, t_x], mask: [b, 1, t_y, t_x] -> path [b, 1, t_y, t_x]"""
    b, _, t_y, t_x = mask.shape
    cum = torch.cumsum(duration, -1)
    cum_flat = cum.view(b * t_x)
    path = sequence_mask(cum_flat, t_y).to(mask.dtype)
    path = path.view(b, t_x, t_y)
    path = path - F.pad(path, [0, 0, 1, 0, 0, 0])[:, :-1]
    return path.unsqueeze(1).transpose(2, 3) * mask


def slice_segments(x, ids_str, segment_size):
    idx = ids_str.view(-1, 1) + torch.arange(segment_size, device=x.device).view(1, -1)
    idx = idx.unsqueeze(1).expand(-1, x.size(1), -1)
    return torch.gather(x, 2, idx)


def rand_slice_segments(x, x_lengths, segment_size):
    b = x.size(0)
    ids_str_max = (x_lengths - segment_size + 1).clamp(min=1)
    ids_str = (torch.rand(b, device=x.device) * ids_str_max).long()
    return slice_segments(x, ids_str, segment_size), ids_str


@torch.jit.script
def fused_add_tanh_sigmoid_multiply(input_a, input_b, n_channels):
    n_channels_int = n_channels[0]
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels_int, :])
    s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
    return t_act * s_act


def subsequent_mask(length):
    return torch.tril(torch.ones(length, length)).unsqueeze(0).unsqueeze(0)


def clip_grad_value_(parameters, clip_value, norm_type=2):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    total = 0.0
    for p in parameters:
        total += p.grad.data.norm(norm_type).item() ** norm_type
        if clip_value is not None:
            p.grad.data.clamp_(min=-clip_value, max=clip_value)
    return total ** (1.0 / norm_type)
