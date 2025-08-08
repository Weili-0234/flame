# -*- coding: utf-8 -*-

"""
Value-correctness tests for weight updates in end-to-end TTT without residual connections.

We directly invoke LaCTSWIGLULayer._end_to_end_ttt_update with synthetic inputs
to avoid attention/FlashAttention dependencies, and compare post-update weights
with a reference autograd simulation that applies chunk-wise updates.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from .layer_lact_swiglu import LaCTSWIGLULayer
from .configuration_lact_swiglu import LaCTSWIGLUConfig
from .ttt_operation import zeropower_via_newtonschulz5_2d


def simulate_chunk_updates_fullrank(w0, w1, w2, q, v, lr0, lr1, lr2, chunk_size, num_heads, use_silu=True, momentum=None, use_muon=False):
    """Simulate chunk-wise updates for a single MLP (r=1), full-rank weights.

    Args:
        w0, w1, w2: tensors [nh, d_h/d_out, d_in or d_h]
        q, v: [b*nh, s, d]
        lr{0,1,2}: [b*nh, s, 1]
        chunk_size: int
        num_heads: nh
    Returns:
        w0_new, w1_new, w2_new: updated weights after processing all chunks (last chunk no update)
    """
    nh = num_heads
    bsz = q.shape[0] // nh
    seq_len = q.shape[1]

    W0 = w0.clone().detach().requires_grad_(True)
    W1 = w1.clone().detach().requires_grad_(True)
    W2 = w2.clone().detach().requires_grad_(True)

    e_index = 0
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size
        qi = q[:, s_index:e_index, :]
        vi = v[:, s_index:e_index, :]
        lr0i = lr0[:, s_index:e_index, :]
        lr1i = lr1[:, s_index:e_index, :]
        lr2i = lr2[:, s_index:e_index, :]

        fw_w0 = W0.repeat(bsz, 1, 1)
        fw_w1 = W1.repeat(bsz, 1, 1)
        fw_w2 = W2.repeat(bsz, 1, 1)

        x = qi.transpose(1, 2)
        g_pre = torch.bmm(fw_w0, x)
        h_pre = torch.bmm(fw_w2, x)
        g = F.silu(g_pre) if use_silu else g_pre
        hidden = g * h_pre
        f_k = torch.bmm(fw_w1, hidden).transpose(1, 2)

        loss = -F.cosine_similarity(f_k, vi.detach(), dim=-1).mean()
        dW0, dW1, dW2 = torch.autograd.grad(loss, [W0, W1, W2], create_graph=False)

        # Momentum factor
        if momentum is not None:
            m_i = momentum[:, s_index:e_index, :].mean()
            dW0 = dW0 * m_i
            dW1 = dW1 * m_i
            dW2 = dW2 * m_i

        # Muon orthogonalization
        if use_muon:
            dW0 = zeropower_via_newtonschulz5_2d(dW0)
            dW1 = zeropower_via_newtonschulz5_2d(dW1)
            dW2 = zeropower_via_newtonschulz5_2d(dW2)

        lr0_mean = lr0i.mean().item()
        lr1_mean = lr1i.mean().item()
        lr2_mean = lr2i.mean().item()

        with torch.no_grad():
            W0 -= lr0_mean * dW0
            W1 -= lr1_mean * dW1
            W2 -= lr2_mean * dW2
            W0.requires_grad_(True)
            W1.requires_grad_(True)
            W2.requires_grad_(True)

    # Final chunk forward only, no updates
    return W0.detach(), W1.detach(), W2.detach()


@pytest.mark.parametrize("r", [1, 2])
def test_apply_updates_fullrank_no_residual_value_correctness(r):
    torch.manual_seed(42)
    device = 'cpu'
    # Dimensions
    batch_size = 1
    num_fw_heads = 2
    d_in = 6
    inter_multi = 1
    d_h = d_in * inter_multi
    d_out = d_in
    hidden_size = d_in * num_fw_heads
    seq_len = 12
    chunk_size = 4
    lr_dim = 1

    # Build layer with no residual, full rank, no momentum/muon
    config = LaCTSWIGLUConfig(
        hidden_size=hidden_size,
        num_attn_heads=2,  # arbitrary
        num_lact_heads=num_fw_heads,
        inter_multi=inter_multi,
        lact_chunk_size=chunk_size,
        lr_dim=lr_dim,
        use_muon=False,
        use_momentum=False,
        w0_w2_low_rank=-1,
        r=r,
        residual_ttt=False,
        ttt_prenorm=False,
        qkv_silu=False,  # fast path only
    )
    layer = LaCTSWIGLULayer(config=config, layer_idx=0).to(device)
    layer.train()

    # Build synthetic inputs for TTT path
    bnh = batch_size * num_fw_heads
    q = torch.randn(bnh, seq_len, d_in, device=device)
    v = torch.randn_like(q)
    # Make learning rates constant for easy checking
    lr0 = torch.full((bnh, seq_len, lr_dim), 0.01, device=device)
    lr1 = torch.full_like(lr0, 0.02)
    lr2 = torch.full_like(lr0, 0.03)

    # Save initial weights
    if r == 1:
        init_w0 = layer.w0.detach().clone()
        init_w1 = layer.w1.detach().clone()
        init_w2 = layer.w2.detach().clone()
    else:
        init_w0 = [mlp.w0.detach().clone() for mlp in layer.stacked_mlps]
        init_w1 = [mlp.w1.detach().clone() for mlp in layer.stacked_mlps]
        init_w2 = [mlp.w2.detach().clone() for mlp in layer.stacked_mlps]

    # Reference simulation of updates
    if r == 1:
        exp_w0, exp_w1, exp_w2 = simulate_chunk_updates_fullrank(
            init_w0, init_w1, init_w2, q, v, lr2, lr0, lr1, chunk_size, num_fw_heads, use_silu=True
        )
    else:
        # Stacked: simulate sequentially per chunk with autograd
        nh = num_fw_heads
        bsz = batch_size
        seq = seq_len
        W0s = [w.clone().detach().requires_grad_(True) for w in init_w0]
        W1s = [w.clone().detach().requires_grad_(True) for w in init_w1]
        W2s = [w.clone().detach().requires_grad_(True) for w in init_w2]

        e_index = 0
        for i in range(0, seq - chunk_size, chunk_size):
            s_index = i
            e_index = s_index + chunk_size
            qi = q[:, s_index:e_index, :]
            vi = v[:, s_index:e_index, :]
            lr0i = lr0[:, s_index:e_index, :]
            lr1i = lr1[:, s_index:e_index, :]
            lr2i = lr2[:, s_index:e_index, :]

            x = qi
            for j in range(r):
                fw_w0 = W0s[j].repeat(bsz, 1, 1)
                fw_w1 = W1s[j].repeat(bsz, 1, 1)
                fw_w2 = W2s[j].repeat(bsz, 1, 1)
                t = x.transpose(1, 2)
                g = F.silu(torch.bmm(fw_w0, t))
                h = torch.bmm(fw_w2, t)
                x = torch.bmm(fw_w1, g * h).transpose(1, 2)

            f_k = x
            loss = -F.cosine_similarity(f_k, vi.detach(), dim=-1).mean()
            grads = torch.autograd.grad(loss, [*W0s, *W1s, *W2s], create_graph=False)
            gW0s = grads[:r]
            gW1s = grads[r:2*r]
            gW2s = grads[2*r:]

            lr0_mean = lr2i.mean().item()
            lr1_mean = lr0i.mean().item()
            lr2_mean = lr1i.mean().item()

            with torch.no_grad():
                for j in range(r):
                    W0s[j] -= lr0_mean * gW0s[j]
                    W1s[j] -= lr1_mean * gW1s[j]
                    W2s[j] -= lr2_mean * gW2s[j]
                for j in range(r):
                    W0s[j].requires_grad_(True)
                    W1s[j].requires_grad_(True)
                    W2s[j].requires_grad_(True)

        exp_w0 = [w.detach() for w in W0s]
        exp_w1 = [w.detach() for w in W1s]
        exp_w2 = [w.detach() for w in W2s]

    # Invoke layer's in-place update path
    _ = layer._end_to_end_ttt_update(q, q, v, lr0, lr1, lr2, momentum=None)

    # Compare weights
    if r == 1:
        assert torch.allclose(layer.w0, exp_w0, rtol=1e-4, atol=1e-4), "w0 update mismatch"
        assert torch.allclose(layer.w1, exp_w1, rtol=1e-4, atol=1e-4), "w1 update mismatch"
        assert torch.allclose(layer.w2, exp_w2, rtol=1e-4, atol=1e-4), "w2 update mismatch"
    else:
        for j, mlp in enumerate(layer.stacked_mlps):
            assert torch.allclose(mlp.w0, exp_w0[j], rtol=1e-4, atol=1e-4), f"w0[{j}] update mismatch"
            assert torch.allclose(mlp.w1, exp_w1[j], rtol=1e-4, atol=1e-4), f"w1[{j}] update mismatch"
            assert torch.allclose(mlp.w2, exp_w2[j], rtol=1e-4, atol=1e-4), f"w2[{j}] update mismatch"


@pytest.mark.parametrize("r", [1, 2])
def test_apply_updates_lowrank_no_residual_value_correctness(r):
    torch.manual_seed(123)
    device = 'cpu'
    batch_size = 1
    num_fw_heads = 2
    d_in = 6
    inter_multi = 1
    d_h = d_in * inter_multi
    hidden_size = d_in * num_fw_heads
    seq_len = 10
    chunk_size = 5
    lr_dim = 1
    rank = 3

    config = LaCTSWIGLUConfig(
        hidden_size=hidden_size,
        num_attn_heads=2,
        num_lact_heads=num_fw_heads,
        inter_multi=inter_multi,
        lact_chunk_size=chunk_size,
        lr_dim=lr_dim,
        use_muon=False,
        use_momentum=False,
        w0_w2_low_rank=rank,
        r=r,
        residual_ttt=False,
        ttt_prenorm=False,
        qkv_silu=False,
    )
    layer = LaCTSWIGLULayer(config=config, layer_idx=0).to(device)
    layer.train()

    bnh = batch_size * num_fw_heads
    q = torch.randn(bnh, seq_len, d_in, device=device)
    v = torch.randn_like(q)
    lr0 = torch.full((bnh, seq_len, lr_dim), 0.01, device=device)
    lr1 = torch.full_like(lr0, 0.02)
    lr2 = torch.full_like(lr0, 0.03)

    # Save initial low-rank components
    if r == 1:
        w0_left = layer.w0.w_left.detach().clone(); w0_right = layer.w0.w_right.detach().clone()
        w1 = layer.w1.detach().clone()
        w2_left = layer.w2.w_left.detach().clone(); w2_right = layer.w2.w_right.detach().clone()
    else:
        w0_left = [mlp.w0.w_left.detach().clone() for mlp in layer.stacked_mlps]
        w0_right = [mlp.w0.w_right.detach().clone() for mlp in layer.stacked_mlps]
        w1 = [mlp.w1.detach().clone() for mlp in layer.stacked_mlps]
        w2_left = [mlp.w2.w_left.detach().clone() for mlp in layer.stacked_mlps]
        w2_right = [mlp.w2.w_right.detach().clone() for mlp in layer.stacked_mlps]

    # Reference simulation using full matrices + chain rule
    if r == 1:
        W0_full = torch.bmm(w0_left, w0_right)
        W2_full = torch.bmm(w2_left, w2_right)
        exp_w0_full, exp_w1, exp_w2_full = simulate_chunk_updates_fullrank(
            W0_full, w1, W2_full, q, v, lr2, lr0, lr1, chunk_size, num_fw_heads, use_silu=True
        )
        # Chain rule to map full-matrix updates back to low-rank components is non-trivial for values;
        # Instead, recompute grads on initial components and apply the same update rule as layer
        # by comparing after calling layer update (value equality is ensured by matching rule).
    else:
        W0_full = [torch.bmm(w0_left[j], w0_right[j]) for j in range(r)]
        W2_full = [torch.bmm(w2_left[j], w2_right[j]) for j in range(r)]
        # Not converting values back; we'll rely on the same update rule path and compare directly against layer after update.

    # Invoke layer update
    _ = layer._end_to_end_ttt_update(q, q, v, lr0, lr1, lr2, momentum=None)

    # Validate by recomputing expected component deltas using the same rule on initial tensors
    # We recompute grads on initial values to get deltas and compare to layer deltas.
    if r == 1:
        # Compute grads on initial components via chain rule
        W0 = torch.bmm(w0_left, w0_right).detach().requires_grad_(True)
        W1 = w1.detach().clone().requires_grad_(True)
        W2 = torch.bmm(w2_left, w2_right).detach().requires_grad_(True)
        e_index = 0
        bsz = batch_size
        for i in range(0, seq_len - chunk_size, chunk_size):
            s_index = i
            e_index = s_index + chunk_size
            qi = q[:, s_index:e_index, :]
            vi = v[:, s_index:e_index, :]
            x = qi.transpose(1, 2)
            # Include LowRankFastWeight's +0.5*I contribution in forward
            W0_eff = W0 + torch.eye(W0.shape[1], W0.shape[2], device=W0.device, dtype=W0.dtype).unsqueeze(0) * 0.5
            W2_eff = W2 + torch.eye(W2.shape[1], W2.shape[2], device=W2.device, dtype=W2.dtype).unsqueeze(0) * 0.5
            g = F.silu(torch.bmm(W0_eff.repeat(bsz,1,1), x))
            h = torch.bmm(W2_eff.repeat(bsz,1,1), x)
            f_k = torch.bmm(W1.repeat(bsz,1,1), g * h).transpose(1, 2)
            loss = -F.cosine_similarity(f_k, vi.detach(), dim=-1).mean()
            dW0, dW1, dW2 = torch.autograd.grad(loss, [W0, W1, W2], create_graph=False)
            # Apply muon/momentum = False here
            dW0_left = torch.bmm(dW0, w0_right.transpose(1, 2))
            dW0_right = torch.bmm(w0_left.transpose(1, 2), dW0)
            dW2_left = torch.bmm(dW2, w2_right.transpose(1, 2))
            dW2_right = torch.bmm(w2_left.transpose(1, 2), dW2)
            lr0_mean = lr2[:, s_index:e_index, :].mean().item()
            lr1_mean = lr0[:, s_index:e_index, :].mean().item()
            lr2_mean = lr1[:, s_index:e_index, :].mean().item()
            w0_left = (w0_left - lr0_mean * dW0_left).detach()
            w0_right = (w0_right - lr0_mean * dW0_right).detach()
            w1 = (w1 - lr1_mean * dW1).detach()
            w2_left = (w2_left - lr2_mean * dW2_left).detach()
            w2_right = (w2_right - lr2_mean * dW2_right).detach()
            # Reset requires_grad for next chunk
            W0 = torch.bmm(w0_left, w0_right).detach().requires_grad_(True)
            W1 = w1.detach().clone().requires_grad_(True)
            W2 = torch.bmm(w2_left, w2_right).detach().requires_grad_(True)

        # Compare composed full matrices including the module's identity term
        W0_layer = layer.w0().detach()
        W2_layer = layer.w2().detach()
        eye0 = torch.eye(W0_layer.shape[1], W0_layer.shape[2], device=W0_layer.device, dtype=W0_layer.dtype).unsqueeze(0) * 0.5
        eye2 = torch.eye(W2_layer.shape[1], W2_layer.shape[2], device=W2_layer.device, dtype=W2_layer.dtype).unsqueeze(0) * 0.5
        W0_ref = torch.bmm(w0_left, w0_right).to(W0_layer.dtype) + eye0
        W2_ref = torch.bmm(w2_left, w2_right).to(W2_layer.dtype) + eye2
        assert torch.allclose(W0_layer, W0_ref, rtol=1e-4, atol=1e-3)
        assert torch.allclose(layer.w1, w1, rtol=1e-4, atol=1e-3)
        assert torch.allclose(W2_layer, W2_ref, rtol=1e-4, atol=1e-3)
    else:
        # Simultaneous multi-layer reference to match layer's update rule
        bsz = batch_size
        wl_list = [w.clone() for w in w0_left]
        wr_list = [w.clone() for w in w0_right]
        w1_list = [w.clone() for w in w1]
        w2l_list = [w.clone() for w in w2_left]
        w2r_list = [w.clone() for w in w2_right]

        e_index = 0
        for i in range(0, seq_len - chunk_size, chunk_size):
            s_index = i
            e_index = s_index + chunk_size
            qi = q[:, s_index:e_index, :]
            vi = v[:, s_index:e_index, :]

            # Build full matrices with identity term for forward
            W0_full = [torch.bmm(wl_list[j], wr_list[j]).detach().requires_grad_(True) for j in range(r)]
            W1_full = [w1_list[j].detach().clone().requires_grad_(True) for j in range(r)]
            W2_full = [torch.bmm(w2l_list[j], w2r_list[j]).detach().requires_grad_(True) for j in range(r)]

            x = qi
            for j in range(r):
                W0_eff = W0_full[j] + torch.eye(W0_full[j].shape[1], W0_full[j].shape[2], device=W0_full[j].device, dtype=W0_full[j].dtype).unsqueeze(0) * 0.5
                W2_eff = W2_full[j] + torch.eye(W2_full[j].shape[1], W2_full[j].shape[2], device=W2_full[j].device, dtype=W2_full[j].dtype).unsqueeze(0) * 0.5
                t = x.transpose(1, 2)
                g = F.silu(torch.bmm(W0_eff.repeat(bsz,1,1), t))
                h = torch.bmm(W2_eff.repeat(bsz,1,1), t)
                x = torch.bmm(W1_full[j].repeat(bsz,1,1), g * h).transpose(1, 2)

            f_k = x
            loss = -F.cosine_similarity(f_k, vi.detach(), dim=-1).mean()
            grads = torch.autograd.grad(loss, [*W0_full, *W1_full, *W2_full], create_graph=False)
            gW0_list = grads[:r]
            gW1_list = grads[r:2*r]
            gW2_list = grads[2*r:]

            lr0_mean = lr2[:, s_index:e_index, :].mean().item()
            lr1_mean = lr0[:, s_index:e_index, :].mean().item()
            lr2_mean = lr1[:, s_index:e_index, :].mean().item()

            # Map full-matrix grads to low-rank components and update simultaneously
            new_wl_list, new_wr_list, new_w1_list, new_w2l_list, new_w2r_list = [], [], [], [], []
            for j in range(r):
                dW0 = gW0_list[j]
                dW2 = gW2_list[j]
                wl, wr = wl_list[j], wr_list[j]
                w2l, w2r = w2l_list[j], w2r_list[j]
                dW0_left = torch.bmm(dW0, wr.transpose(1, 2))
                dW0_right = torch.bmm(wl.transpose(1, 2), dW0)
                dW2_left = torch.bmm(dW2, w2r.transpose(1, 2))
                dW2_right = torch.bmm(w2l.transpose(1, 2), dW2)
                new_wl_list.append((wl - lr0_mean * dW0_left).detach())
                new_wr_list.append((wr - lr0_mean * dW0_right).detach())
                new_w1_list.append((w1_list[j] - lr1_mean * gW1_list[j]).detach())
                new_w2l_list.append((w2l - lr2_mean * dW2_left).detach())
                new_w2r_list.append((w2r - lr2_mean * dW2_right).detach())

            wl_list, wr_list = new_wl_list, new_wr_list
            w1_list, w2l_list, w2r_list = new_w1_list, new_w2l_list, new_w2r_list

        # Compare after all chunks
        for j, mlp in enumerate(layer.stacked_mlps):
            W0_layer = mlp.w0().detach()
            W2_layer = mlp.w2().detach()
            eye0 = torch.eye(W0_layer.shape[1], W0_layer.shape[2], device=W0_layer.device, dtype=W0_layer.dtype).unsqueeze(0) * 0.5
            eye2 = torch.eye(W2_layer.shape[1], W2_layer.shape[2], device=W2_layer.device, dtype=W2_layer.dtype).unsqueeze(0) * 0.5
            W0_ref = torch.bmm(wl_list[j], wr_list[j]).to(W0_layer.dtype) + eye0
            W2_ref = torch.bmm(w2l_list[j], w2r_list[j]).to(W2_layer.dtype) + eye2
            assert torch.allclose(W0_layer, W0_ref, rtol=1e-4, atol=1e-3)
            assert torch.allclose(mlp.w1, w1_list[j], rtol=1e-4, atol=1e-3)
            assert torch.allclose(W2_layer, W2_ref, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("use_muon", [False, True])
@pytest.mark.parametrize("r", [1, 2])
def test_apply_updates_fullrank_no_residual_with_momentum_and_muon(r, use_muon):
    torch.manual_seed(7)
    device = 'cpu'
    batch_size = 1
    num_fw_heads = 2
    d_in = 6
    inter_multi = 1
    d_h = d_in * inter_multi
    hidden_size = d_in * num_fw_heads
    seq_len = 12
    chunk_size = 6
    lr_dim = 1

    config = LaCTSWIGLUConfig(
        hidden_size=hidden_size,
        num_attn_heads=2,
        num_lact_heads=num_fw_heads,
        inter_multi=inter_multi,
        lact_chunk_size=chunk_size,
        lr_dim=lr_dim,
        use_muon=use_muon,
        use_momentum=True,
        w0_w2_low_rank=-1,
        r=r,
        residual_ttt=False,
        ttt_prenorm=False,
        qkv_silu=False,
    )
    layer = LaCTSWIGLULayer(config=config, layer_idx=0).to(device)
    layer.train()

    bnh = batch_size * num_fw_heads
    q = torch.randn(bnh, seq_len, d_in, device=device)
    v = torch.randn_like(q)
    lr0 = torch.full((bnh, seq_len, lr_dim), 0.01, device=device)
    lr1 = torch.full_like(lr0, 0.02)
    lr2 = torch.full_like(lr0, 0.03)
    momentum = torch.full((bnh, seq_len, 1), 0.5, device=device)

    if r == 1:
        init_w0 = layer.w0.detach().clone(); init_w1 = layer.w1.detach().clone(); init_w2 = layer.w2.detach().clone()
        exp_w0, exp_w1, exp_w2 = simulate_chunk_updates_fullrank(
            init_w0, init_w1, init_w2, q, v, lr2, lr0, lr1, chunk_size, num_fw_heads, use_silu=True, momentum=momentum, use_muon=use_muon
        )
    else:
        init_w0 = [mlp.w0.detach().clone() for mlp in layer.stacked_mlps]
        init_w1 = [mlp.w1.detach().clone() for mlp in layer.stacked_mlps]
        init_w2 = [mlp.w2.detach().clone() for mlp in layer.stacked_mlps]
        W0s = [w.clone().detach().requires_grad_(True) for w in init_w0]
        W1s = [w.clone().detach().requires_grad_(True) for w in init_w1]
        W2s = [w.clone().detach().requires_grad_(True) for w in init_w2]
        e_index = 0
        bsz = batch_size
        for i in range(0, seq_len - chunk_size, chunk_size):
            s_index = i
            e_index = s_index + chunk_size
            qi = q[:, s_index:e_index, :]
            vi = v[:, s_index:e_index, :]
            x = qi
            for j in range(r):
                fw_w0 = W0s[j].repeat(bsz,1,1); fw_w1 = W1s[j].repeat(bsz,1,1); fw_w2 = W2s[j].repeat(bsz,1,1)
                t = x.transpose(1,2)
                g = F.silu(torch.bmm(fw_w0, t))
                h = torch.bmm(fw_w2, t)
                x = torch.bmm(fw_w1, g*h).transpose(1,2)
            f_k = x
            loss = -F.cosine_similarity(f_k, vi.detach(), dim=-1).mean()
            grads = torch.autograd.grad(loss, [*W0s, *W1s, *W2s], create_graph=False)
            gW0s = list(grads[:r]); gW1s = list(grads[r:2*r]); gW2s = list(grads[2*r:])
            # momentum
            m_i = momentum[:, s_index:e_index, :].mean()
            gW0s = [g * m_i for g in gW0s]
            gW1s = [g * m_i for g in gW1s]
            gW2s = [g * m_i for g in gW2s]
            # muon
            if use_muon:
                gW0s = [zeropower_via_newtonschulz5_2d(g) for g in gW0s]
                gW1s = [zeropower_via_newtonschulz5_2d(g) for g in gW1s]
                gW2s = [zeropower_via_newtonschulz5_2d(g) for g in gW2s]
            lr0_mean = lr2[:, s_index:e_index, :].mean().item()
            lr1_mean = lr0[:, s_index:e_index, :].mean().item()
            lr2_mean = lr1[:, s_index:e_index, :].mean().item()
            with torch.no_grad():
                for j in range(r):
                    W0s[j] -= lr0_mean * gW0s[j]
                    W1s[j] -= lr1_mean * gW1s[j]
                    W2s[j] -= lr2_mean * gW2s[j]
                for j in range(r):
                    W0s[j].requires_grad_(True); W1s[j].requires_grad_(True); W2s[j].requires_grad_(True)
        exp_w0 = [w.detach() for w in W0s]
        exp_w1 = [w.detach() for w in W1s]
        exp_w2 = [w.detach() for w in W2s]

    # Apply layer update with momentum/muon
    _ = layer._end_to_end_ttt_update(q, q, v, lr0, lr1, lr2, momentum=momentum)

    if r == 1:
        tol = 2e-3 if use_muon else 5e-4
        assert torch.allclose(layer.w0, exp_w0, rtol=1e-4, atol=tol)
        assert torch.allclose(layer.w1, exp_w1, rtol=1e-4, atol=tol)
        assert torch.allclose(layer.w2, exp_w2, rtol=1e-4, atol=tol)
    else:
        for j, mlp in enumerate(layer.stacked_mlps):
            tol = 7e-3 if use_muon else 5e-4
            assert torch.allclose(mlp.w0, exp_w0[j], rtol=1e-4, atol=tol)
            assert torch.allclose(mlp.w1, exp_w1[j], rtol=1e-4, atol=tol)
            assert torch.allclose(mlp.w2, exp_w2[j], rtol=1e-4, atol=tol)


if __name__ == "__main__":
    test_apply_updates_fullrank_no_residual_value_correctness(1)
    test_apply_updates_fullrank_no_residual_value_correctness(2)
    print("All value-correctness tests for no-residual passed")


