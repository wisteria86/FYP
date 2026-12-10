"""Monotonic Alignment Search with numba (no Cython build, works on Windows)."""

import numba
import numpy as np
import torch


@numba.jit(numba.void(numba.int32[:, :, ::1], numba.float32[:, :, ::1],
                      numba.int32[::1], numba.int32[::1]),
           nopython=True, nogil=True, parallel=True)
def _maximum_path_batch(paths, values, t_ys, t_xs):
    b = paths.shape[0]
    for k in numba.prange(b):
        path, value, t_y, t_x = paths[k], values[k], t_ys[k], t_xs[k]
        max_neg_val = -1e9
        for y in range(t_y):
            for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
                v_cur = max_neg_val if x == y else value[y - 1, x]
                if x == 0:
                    v_prev = 0.0 if y == 0 else max_neg_val
                else:
                    v_prev = value[y - 1, x - 1]
                value[y, x] += max(v_prev, v_cur)
        index = t_x - 1
        for y in range(t_y - 1, -1, -1):
            path[y, index] = 1
            if index != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
                index = index - 1


def maximum_path(neg_cent, mask):
    """neg_cent: [b, t_t, t_s], mask: [b, t_t, t_s] -> path [b, t_t, t_s]"""
    device, dtype = neg_cent.device, neg_cent.dtype
    neg_cent = np.ascontiguousarray(neg_cent.detach().float().cpu().numpy(), dtype=np.float32)
    path = np.zeros(neg_cent.shape, dtype=np.int32)
    t_t_max = mask.sum(1)[:, 0].detach().cpu().numpy().astype(np.int32)
    t_s_max = mask.sum(2)[:, 0].detach().cpu().numpy().astype(np.int32)
    _maximum_path_batch(path, neg_cent, t_t_max, t_s_max)
    return torch.from_numpy(path).to(device=device, dtype=dtype)
