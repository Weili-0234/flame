# -*- coding: utf-8 -*-

"""
GPU coverage tests for LaCTSWIGLULayer toggles:
- ttt_prenorm on/off
- ttt_nope on/off
- residual_ttt on/off
- r in {1, 2}
- low-rank vs full-rank
- varied chunk_size, multi-batch, and different numbers of heads

Each case does a forward and backward pass in bf16 to ensure FlashAttention
compatibility, verifying no NaNs/Infs and that gradients flow.
"""

import torch
import pytest

from .layer_lact_swiglu import LaCTSWIGLULayer
from .configuration_lact_swiglu import LaCTSWIGLUConfig


def run_case(case):
    device = 'cuda'
    torch.cuda.set_device(0)

    # Unpack case
    r = case['r']
    residual_ttt = case['residual_ttt']
    ttt_prenorm = case['ttt_prenorm']
    ttt_nope = case['ttt_nope']
    low_rank = case['low_rank']
    num_lact_heads = case['num_lact_heads']
    num_attn_heads = case['num_attn_heads']
    hidden_size = case['hidden_size']
    seq_len = case['seq_len']
    chunk_size = case['chunk_size']
    batch_size = case['batch_size']

    dtype = torch.bfloat16

    config = LaCTSWIGLUConfig(
        hidden_size=hidden_size,
        num_attn_heads=num_attn_heads,
        num_lact_heads=num_lact_heads,
        inter_multi=1.0,
        window_size=256,
        lact_chunk_size=chunk_size,
        qkv_bias=False,
        attn_qk_norm=False,
        qkv_silu=False,
        lr_dim=1,
        use_muon=False,
        lr_parameterization="mamba",
        learnable_ttt_scale=False,
        ttt_prenorm=ttt_prenorm,
        ttt_nope=ttt_nope,
        rope_theta=10000.0,
        max_position_embeddings=max(seq_len, 256),
        w0_w2_low_rank=(4 if low_rank else -1),
        use_momentum=False,
        ttt_loss_type="dot_product",
        fw_init_gain=0.5,
        r=r,
        residual_ttt=residual_ttt,
        greedy_ttt=False,
    )

    layer = LaCTSWIGLULayer(config=config, layer_idx=0).to(device).to(dtype)
    layer.train()  # use manual fast path in training

    hidden_states = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)

    out, _, _ = layer(hidden_states)
    assert out.shape == (batch_size, seq_len, hidden_size)
    assert torch.isfinite(out).all()

    loss = out.sum().to(torch.float32)
    loss.backward()

    # Verify gradients exist and are finite
    grads_present = False
    for p in layer.parameters():
        if p.requires_grad and p.grad is not None:
            grads_present = True
            assert torch.isfinite(p.grad).all()
    assert grads_present, "No gradients found for layer parameters"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("case", [
    # Small cases, varied toggles
    {
        'r': 1, 'residual_ttt': False, 'ttt_prenorm': False, 'ttt_nope': False,
        'low_rank': False, 'num_lact_heads': 4, 'num_attn_heads': 8,
        'hidden_size': 256, 'seq_len': 128, 'chunk_size': 32, 'batch_size': 1,
    },
    {
        'r': 2, 'residual_ttt': False, 'ttt_prenorm': True, 'ttt_nope': False,
        'low_rank': False, 'num_lact_heads': 8, 'num_attn_heads': 8,
        'hidden_size': 256, 'seq_len': 128, 'chunk_size': 16, 'batch_size': 2,
    },
    {
        'r': 2, 'residual_ttt': True, 'ttt_prenorm': False, 'ttt_nope': True,
        'low_rank': True, 'num_lact_heads': 4, 'num_attn_heads': 8,
        'hidden_size': 256, 'seq_len': 96, 'chunk_size': 32, 'batch_size': 2,
    },
    {
        'r': 1, 'residual_ttt': True, 'ttt_prenorm': True, 'ttt_nope': True,
        'low_rank': True, 'num_lact_heads': 8, 'num_attn_heads': 8,
        'hidden_size': 256, 'seq_len': 64, 'chunk_size': 16, 'batch_size': 3,
    },
])
def test_ttt_layer_toggles_gpu(case):
    run_case(case)


