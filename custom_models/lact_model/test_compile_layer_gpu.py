# -*- coding: utf-8 -*-

import pytest
import torch

from .layer_lact_swiglu import LaCTSWIGLULayer
from .configuration_lact_swiglu import LaCTSWIGLUConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not hasattr(torch, 'compile'), reason="torch.compile not available")
@pytest.mark.parametrize("r,residual_ttt,low_rank", [
    (1, False, False),
    (2, True, False),
    (2, True, True),
])
def test_layer_compiles_and_runs_bf16(r, residual_ttt, low_rank):
    device = 'cuda'
    torch.cuda.set_device(0)
    torch.manual_seed(0)

    hidden_size = 256
    num_attn_heads = 8
    num_lact_heads = 4
    seq_len = 96
    batch_size = 2

    config = LaCTSWIGLUConfig(
        hidden_size=hidden_size,
        num_attn_heads=num_attn_heads,
        num_lact_heads=num_lact_heads,
        inter_multi=1.0,
        window_size=64,
        lact_chunk_size=32,
        qkv_bias=False,
        attn_qk_norm=False,
        qkv_silu=False,
        lr_dim=1,
        use_muon=False,
        lr_parameterization="mamba",
        learnable_ttt_scale=False,
        ttt_prenorm=False,
        ttt_nope=False,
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

    layer = LaCTSWIGLULayer(config=config, layer_idx=0).to(device).to(torch.bfloat16)
    layer.train()

    compiled = torch.compile(layer, mode="default", fullgraph=False, dynamic=True)

    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
    out, _, _ = compiled(x)
    assert out.shape == (batch_size, seq_len, hidden_size)
    assert torch.isfinite(out).all()
    loss = out.sum().to(torch.float32)
    loss.backward()
    has_grads = any(p.grad is not None for p in layer.parameters() if p.requires_grad)
    assert has_grads


