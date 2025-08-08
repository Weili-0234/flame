# -*- coding: utf-8 -*-

"""
GPU mixed-precision parity tests (fp16, bf16) for the manual fast-path vs a
no-update reference forward. Ensures output parity across dtypes and configs.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from .ttt_fast_path import apply_stacked_ttt_function


def create_test_weights(r: int, num_heads: int, d_h: int, d_in: int, d_out: int, device='cuda', dtype=torch.float16):
    w0s, w1s, w2s = [], [], []
    for _ in range(r):
        w0 = torch.randn(num_heads, d_h, d_in, device=device, dtype=dtype, requires_grad=True)
        w1 = torch.randn(num_heads, d_out, d_h, device=device, dtype=dtype, requires_grad=True)
        w2 = torch.randn(num_heads, d_h, d_in, device=device, dtype=dtype, requires_grad=True)
        nn.init.normal_(w0, mean=0.0, std=1.0 / math.sqrt(d_in))
        nn.init.normal_(w1, mean=0.0, std=1.0 / math.sqrt(d_h))
        nn.init.normal_(w2, mean=0.0, std=1.0 / math.sqrt(d_in))
        w0s.append(w0)
        w1s.append(w1)
        w2s.append(w2)
    return w0s, w1s, w2s


def reference_no_update_forward(w0s, w1s, w2s, q, chunk_size, residual_ttt: bool):
    r = len(w0s)
    nh = w0s[0].shape[0]
    bsz = q.shape[0] // nh
    seq_len = q.shape[1]
    device = q.device

    output = torch.zeros_like(q)
    e_index = 0
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size
        qi = q[:, s_index:e_index, :]

        current = qi
        for j in range(r):
            fw0 = w0s[j].repeat(bsz, 1, 1)
            fw1 = w1s[j].repeat(bsz, 1, 1)
            fw2 = w2s[j].repeat(bsz, 1, 1)
            x = current.transpose(1, 2)
            g_pre = torch.bmm(fw0, x)
            h_pre = torch.bmm(fw2, x)
            g = F.silu(g_pre)
            hidden = g * h_pre
            y = torch.bmm(fw1, hidden).transpose(1, 2)
            if residual_ttt and j < r - 1:
                current = current + y
            else:
                current = y
        output[:, s_index:e_index, :] = current

    s_index = e_index
    e_index = seq_len
    if s_index < seq_len:
        qi = q[:, s_index:e_index, :]
        current = qi
        for j in range(r):
            fw0 = w0s[j].repeat(bsz, 1, 1)
            fw1 = w1s[j].repeat(bsz, 1, 1)
            fw2 = w2s[j].repeat(bsz, 1, 1)
            x = current.transpose(1, 2)
            g_pre = torch.bmm(fw0, x)
            h_pre = torch.bmm(fw2, x)
            g = F.silu(g_pre)
            hidden = g * h_pre
            y = torch.bmm(fw1, hidden).transpose(1, 2)
            if residual_ttt and j < r - 1:
                current = current + y
            else:
                current = y
        output[:, s_index:e_index, :] = current

    return output


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype,atol", [(torch.float16, 1e-3), (torch.bfloat16, 2e-3)])
@pytest.mark.parametrize("r", [1, 2])
@pytest.mark.parametrize("residual_ttt", [False, True])
def test_fast_path_parity_mixed_precision(dtype, atol, r, residual_ttt):
    torch.cuda.set_device(0)
    torch.manual_seed(1234)
    device = 'cuda'

    # Small but non-trivial dimensions
    num_heads = 2
    batch_size = 2
    d_in = 16
    d_h = 16
    d_out = d_in
    seq_len = 256
    chunk_size = 64

    # Weights and inputs
    w0s, w1s, w2s = create_test_weights(r, num_heads, d_h, d_in, d_out, device=device, dtype=torch.float32)
    # Keep master weights in fp32 to avoid dtype init drift; cast copies per-path
    w0s_mp = [w.to(dtype) for w in w0s]
    w1s_mp = [w.to(dtype) for w in w1s]
    w2s_mp = [w.to(dtype) for w in w2s]

    q = torch.randn(batch_size * num_heads, seq_len, d_in, device=device, dtype=dtype, requires_grad=False)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    lr0 = torch.zeros(batch_size * num_heads, seq_len, 1, device=device, dtype=torch.float32)
    lr1 = torch.zeros_like(lr0)
    lr2 = torch.zeros_like(lr0)

    config = {
        'chunk_size': chunk_size,
        'r': r,
        'use_muon': False,
        'w0_w2_low_rank': -1,
        'residual_ttt': residual_ttt,
    }

    # Fast-path
    out_fast = apply_stacked_ttt_function(w0s_mp, w1s_mp, w2s_mp, q, k, v, lr0, lr1, lr2, None, config)

    # Reference no-update forward
    out_ref = reference_no_update_forward(w0s_mp, w1s_mp, w2s_mp, q, chunk_size, residual_ttt)

    assert out_fast.shape == out_ref.shape
    assert torch.allclose(out_fast, out_ref, rtol=1e-3, atol=atol)


