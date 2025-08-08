# -*- coding: utf-8 -*-

"""
Stricter tests for manual-backprop TTT fast path with residual connections.

We compare outputs and gradients against a PyTorch autograd reference that
implements the same no-update per-chunk forward as the fast path.
Covers r=1 and r>1, full-rank and low-rank fast weights.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from .ttt_fast_path import apply_stacked_ttt_function


def reference_no_update_forward(w0s, w1s, w2s, q, chunk_size, residual_ttt: bool):
    """Reference forward that matches the fast-path no-update semantics.

    Args:
        w0s, w1s, w2s: lists of tensors [num_heads, d_h/d_out, d_in or d_h]
        q: [b*nh, s, d]
        chunk_size: int
        residual_ttt: bool
    Returns:
        output: [b*nh, s, d]
    """
    r = len(w0s)
    nh = w0s[0].shape[0]
    bsz = q.shape[0] // nh
    seq_len = q.shape[1]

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
            x = current.to(fw0.dtype).transpose(1, 2)
            g_pre = torch.bmm(fw0, x)
            h_pre = torch.bmm(fw2, x)
            g = F.silu(g_pre)
            hidden = g * h_pre
            y = torch.bmm(fw1, hidden).transpose(1, 2).to(current.dtype)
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
            x = current.to(fw0.dtype).transpose(1, 2)
            g_pre = torch.bmm(fw0, x)
            h_pre = torch.bmm(fw2, x)
            g = F.silu(g_pre)
            hidden = g * h_pre
            y = torch.bmm(fw1, hidden).transpose(1, 2).to(current.dtype)
            if residual_ttt and j < r - 1:
                current = current + y
            else:
                current = y
        output[:, s_index:e_index, :] = current

    return output


def make_fullrank_weights(r, num_heads, d_h, d_in, d_out, dtype=torch.float32, device='cpu', requires_grad=True):
    w0s = []
    w1s = []
    w2s = []
    for _ in range(r):
        w0 = torch.randn(num_heads, d_h, d_in, device=device, dtype=dtype, requires_grad=requires_grad)
        w1 = torch.randn(num_heads, d_out, d_h, device=device, dtype=dtype, requires_grad=requires_grad)
        w2 = torch.randn(num_heads, d_h, d_in, device=device, dtype=dtype, requires_grad=requires_grad)
        nn.init.normal_(w0, mean=0.0, std=1.0 / math.sqrt(d_in))
        nn.init.normal_(w1, mean=0.0, std=1.0 / math.sqrt(d_h))
        nn.init.normal_(w2, mean=0.0, std=1.0 / math.sqrt(d_in))
        w0s.append(w0)
        w1s.append(w1)
        w2s.append(w2)
    return w0s, w1s, w2s


def make_lowrank_weights(r, num_heads, d_h, d_in, rank, dtype=torch.float32, device='cpu', requires_grad=True):
    w0_lefts, w0_rights, w2_lefts, w2_rights, w1s = [], [], [], [], []
    for _ in range(r):
        w0_left = torch.randn(num_heads, d_h, rank, device=device, dtype=dtype, requires_grad=requires_grad)
        w0_right = torch.randn(num_heads, rank, d_in, device=device, dtype=dtype, requires_grad=requires_grad)
        w2_left = torch.randn(num_heads, d_h, rank, device=device, dtype=dtype, requires_grad=requires_grad)
        w2_right = torch.randn(num_heads, rank, d_in, device=device, dtype=dtype, requires_grad=requires_grad)
        # d_out should equal d_in for TTT block
        w1 = torch.randn(num_heads, d_in, d_h, device=device, dtype=dtype, requires_grad=requires_grad)
        nn.init.normal_(w0_left, mean=0.0, std=1.0 / math.sqrt(rank))
        nn.init.normal_(w0_right, mean=0.0, std=1.0 / math.sqrt(d_in))
        nn.init.normal_(w2_left, mean=0.0, std=1.0 / math.sqrt(rank))
        nn.init.normal_(w2_right, mean=0.0, std=1.0 / math.sqrt(d_in))
        nn.init.normal_(w1, mean=0.0, std=1.0 / math.sqrt(d_h))
        w0_lefts.append(w0_left)
        w0_rights.append(w0_right)
        w2_lefts.append(w2_left)
        w2_rights.append(w2_right)
        w1s.append(w1)
    return w0_lefts, w0_rights, w2_lefts, w2_rights, w1s


@pytest.mark.parametrize("r,residual_ttt", [(1, True), (2, True)])
def test_value_correctness_fullrank_residual_forward(r, residual_ttt):
    torch.manual_seed(0)
    device = 'cpu'
    num_heads = 2
    batch_size = 2
    seq_len = 16
    d_in = 8
    d_h = 16
    d_out = d_in
    lr_dim = 1
    chunk_size = 8

    w0s, w1s, w2s = make_fullrank_weights(r, num_heads, d_h, d_in, d_out, device=device)
    q = torch.randn(batch_size * num_heads, seq_len, d_in, device=device, dtype=torch.float32, requires_grad=True)

    # Prepare unused placeholders for API compatibility
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    lr0 = torch.zeros(batch_size * num_heads, seq_len, lr_dim, device=device)
    lr1 = torch.zeros_like(lr0)
    lr2 = torch.zeros_like(lr0)

    config = {
        'chunk_size': chunk_size,
        'r': r,
        'use_muon': False,
        'w0_w2_low_rank': -1,
        'residual_ttt': residual_ttt,
    }

    with torch.no_grad():
        ref_out = reference_no_update_forward(w0s, w1s, w2s, q, chunk_size, residual_ttt)

    out = apply_stacked_ttt_function(w0s, w1s, w2s, q, k, v, lr0, lr1, lr2, None, config)
    assert torch.allclose(out, ref_out, rtol=1e-4, atol=1e-4), "Fast-path output mismatch with reference"


@pytest.mark.parametrize("r,residual_ttt", [(1, True), (2, True)])
def test_gradient_correctness_fullrank_residual(r, residual_ttt):
    torch.manual_seed(123)
    device = 'cpu'
    num_heads = 1
    batch_size = 1
    seq_len = 12
    d_in = 6
    d_h = 10
    d_out = d_in
    lr_dim = 1
    chunk_size = 6

    # Build weights for both paths (separate copies to avoid grad interference)
    w0s_a, w1s_a, w2s_a = make_fullrank_weights(r, num_heads, d_h, d_in, d_out, device=device)
    w0s_b = [w.clone().detach().requires_grad_(True) for w in w0s_a]
    w1s_b = [w.clone().detach().requires_grad_(True) for w in w1s_a]
    w2s_b = [w.clone().detach().requires_grad_(True) for w in w2s_a]

    q_a = torch.randn(batch_size * num_heads, seq_len, d_in, device=device, requires_grad=True)
    q_b = q_a.clone().detach().requires_grad_(True)
    k = torch.zeros_like(q_a)
    v = torch.zeros_like(q_a)
    lr0 = torch.zeros(batch_size * num_heads, seq_len, lr_dim, device=device)
    lr1 = torch.zeros_like(lr0)
    lr2 = torch.zeros_like(lr0)

    config = {
        'chunk_size': chunk_size,
        'r': r,
        'use_muon': False,
        'w0_w2_low_rank': -1,
        'residual_ttt': residual_ttt,
    }

    # Reference autograd
    ref_out = reference_no_update_forward(w0s_a, w1s_a, w2s_a, q_a, chunk_size, residual_ttt)
    ref_loss = ref_out.sum()
    ref_loss.backward()

    # Fast-path
    out = apply_stacked_ttt_function(w0s_b, w1s_b, w2s_b, q_b, k, v, lr0, lr1, lr2, None, config)
    loss = out.sum()
    loss.backward()

    # Compare grads
    for j in range(r):
        assert torch.allclose(w0s_b[j].grad, w0s_a[j].grad, rtol=1e-4, atol=1e-4), f"w0 grad mismatch at layer {j}"
        assert torch.allclose(w1s_b[j].grad, w1s_a[j].grad, rtol=1e-4, atol=1e-4), f"w1 grad mismatch at layer {j}"
        assert torch.allclose(w2s_b[j].grad, w2s_a[j].grad, rtol=1e-4, atol=1e-4), f"w2 grad mismatch at layer {j}"
    assert torch.allclose(q_b.grad, q_a.grad, rtol=1e-4, atol=1e-4), "q grad mismatch"


@pytest.mark.parametrize("r,residual_ttt", [(2, True)])
def test_gradient_correctness_lowrank_residual(r, residual_ttt):
    torch.manual_seed(321)
    device = 'cpu'
    num_heads = 1
    batch_size = 1
    seq_len = 10
    d_in = 6
    d_h = 8
    rank = 4
    lr_dim = 1
    chunk_size = 5

    # Low-rank weights
    w0l_a, w0r_a, w2l_a, w2r_a, w1_a = make_lowrank_weights(r, num_heads, d_h, d_in, rank, device=device)
    # Compose full matrices for reference path
    w0_full_a = [torch.bmm(w0l_a[j], w0r_a[j]) for j in range(r)]
    w2_full_a = [torch.bmm(w2l_a[j], w2r_a[j]) for j in range(r)]

    # Clone for fast-path (low-rank inputs)
    w0l_b = [w.clone().detach().requires_grad_(True) for w in w0l_a]
    w0r_b = [w.clone().detach().requires_grad_(True) for w in w0r_a]
    w2l_b = [w.clone().detach().requires_grad_(True) for w in w2l_a]
    w2r_b = [w.clone().detach().requires_grad_(True) for w in w2r_a]
    w1_b = [w.clone().detach().requires_grad_(True) for w in w1_a]

    q_a = torch.randn(batch_size * num_heads, seq_len, d_in, device=device, requires_grad=True)
    q_b = q_a.clone().detach().requires_grad_(True)
    k = torch.zeros_like(q_a)
    v = torch.zeros_like(q_a)
    lr0 = torch.zeros(batch_size * num_heads, seq_len, lr_dim, device=device)
    lr1 = torch.zeros_like(lr0)
    lr2 = torch.zeros_like(lr0)

    config = {
        'chunk_size': chunk_size,
        'r': r,
        'use_muon': False,
        'w0_w2_low_rank': rank,
        'residual_ttt': residual_ttt,
    }

    # Reference autograd with composed full matrices
    ref_out = reference_no_update_forward(w0_full_a, w1_a, w2_full_a, q_a, chunk_size, residual_ttt)
    ref_loss = ref_out.sum()
    # Collect reference gradients in one autograd.grad call (retain_graph not needed afterwards)
    grad_vars = [q_a, *w1_a, *w0_full_a, *w2_full_a]
    ref_grads = torch.autograd.grad(ref_loss, grad_vars, retain_graph=False, allow_unused=False)
    gq = ref_grads[0]
    gw1_list = list(ref_grads[1:1+r])
    gW0_list = list(ref_grads[1+r:1+2*r])
    gW2_list = list(ref_grads[1+2*r:1+3*r])

    # Build minimal containers expected by apply_stacked_ttt_function (with .w_left/.w_right)
    class LR:
        def __init__(self, left, right):
            self.w_left = left
            self.w_right = right

    w0_modules = [LR(w0l_b[j], w0r_b[j]) for j in range(r)]
    w2_modules = [LR(w2l_b[j], w2r_b[j]) for j in range(r)]

    # Fast-path with low-rank inputs (containers)
    out = apply_stacked_ttt_function(w0_modules, w1_b, w2_modules, q_b, k, v, lr0, lr1, lr2, None, config)
    loss = out.sum()
    loss.backward()

    # Chain rule to compare low-rank grads: dL/dW_left and dL/dW_right from full-matrix grads
    for j in range(r):
        dW0 = gW0_list[j]
        dW2 = gW2_list[j]
        # Manual chain rule
        dW0_left = torch.bmm(dW0, w0r_a[j].transpose(1, 2))
        dW0_right = torch.bmm(w0l_a[j].transpose(1, 2), dW0)
        dW2_left = torch.bmm(dW2, w2r_a[j].transpose(1, 2))
        dW2_right = torch.bmm(w2l_a[j].transpose(1, 2), dW2)

        assert torch.allclose(w0l_b[j].grad, dW0_left, rtol=1e-4, atol=1e-4), f"low-rank w0_left grad mismatch at {j}"
        assert torch.allclose(w0r_b[j].grad, dW0_right, rtol=1e-4, atol=1e-4), f"low-rank w0_right grad mismatch at {j}"
        assert torch.allclose(w2l_b[j].grad, dW2_left, rtol=1e-4, atol=1e-4), f"low-rank w2_left grad mismatch at {j}"
        assert torch.allclose(w2r_b[j].grad, dW2_right, rtol=1e-4, atol=1e-4), f"low-rank w2_right grad mismatch at {j}"
        assert torch.allclose(w1_b[j].grad, gw1_list[j], rtol=1e-4, atol=1e-4)
    assert torch.allclose(q_b.grad, gq, rtol=1e-4, atol=1e-4), "q grad mismatch (low-rank)"


if __name__ == "__main__":
    # Simple local run
    test_value_correctness_fullrank_residual_forward(1, True)
    test_value_correctness_fullrank_residual_forward(2, True)
    test_gradient_correctness_fullrank_residual(1, True)
    test_gradient_correctness_fullrank_residual(2, True)
    test_gradient_correctness_lowrank_residual(2, True)
    print("All residual tests passed")


