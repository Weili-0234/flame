"""
2-layer residual SwiGLU TTT operation with critical bug fixes.

This module contains the corrected implementation of the block_causal_lact_r2_residual_swiglu function
with the following critical fixes:

1. **Correct Loss Gradient**: Uses negative dot product loss (-vi) instead of MSE (output - vi)
2. **Proper Residual Backprop**: Correctly accumulates gradients through residual connection  
3. **Efficient Forward Pass**: Single computation with cached activations, no redundant passes
4. **Clean Implementation**: Direct gradient computation without redundant calculations

These fixes address:
- Gradient explosion and training instability
- Excessive memory usage due to redundant computations
- Mathematically incorrect gradients through residual connections
"""

import torch
import torch.nn.functional as F

try:
    from .ttt_operation import silu_backprop, zeropower_via_newtonschulz5
except ImportError:
    # Fallback for direct execution or testing
    try:
        from ttt_operation import silu_backprop, zeropower_via_newtonschulz5
    except ImportError:
        # Manual implementation of silu_backprop for testing
        def silu_backprop(dy: torch.Tensor, x: torch.Tensor):
            """SiLU backward pass: dy * sigma * (1 + x * (1 - sigma))"""
            sigma = torch.sigmoid(x)
            return dy * sigma * (1 + x * (1 - sigma))
        
        def zeropower_via_newtonschulz5(G):
            """Newton-Schulz iteration for orthogonalization."""
            assert len(G.shape) == 3
            X = G.bfloat16()
            if G.size(1) > G.size(2):
                X = X.transpose(1, 2)
            # Ensure spectral norm is at most 1
            X = X / (X.norm(dim=(1, 2), keepdim=True) + 1e-7)
            # Perform the NS iterations
            for a, b, c in [
                (4.0848, -6.8946, 2.9270),
                (3.9505, -6.3029, 2.6377),
                (3.7418, -5.5913, 2.3037),
                (2.8769, -3.1427, 1.2046),
                (2.8366, -3.0525, 1.2012),
            ]:
                A = X @ X.transpose(1, 2)
                B = b * A + c * A @ A
                X = a * X + B @ X
            
            if G.size(1) > G.size(2):
                X = X.transpose(1, 2)
            return X


def block_causal_lact_r2_residual_swiglu_fixed(
    # First layer weights
    w0_1: torch.Tensor,  # [b, d_h, d_in]
    w1_1: torch.Tensor,  # [b, d_in, d_h] - note d_in for residual connection
    w2_1: torch.Tensor,  # [b, d_h, d_in]
    # Second layer weights  
    w0_2: torch.Tensor,  # [b, d_h, d_in]
    w1_2: torch.Tensor,  # [b, d_out, d_h]
    w2_2: torch.Tensor,  # [b, d_h, d_in]
    # Inputs
    q: torch.Tensor,     # [b, l, d_in]
    k: torch.Tensor,     # [b, l, d_in]  
    v: torch.Tensor,     # [b, l, d_out]
    # Learning rates for each layer
    lr0_1: torch.Tensor, # [b, l, 1] - first layer gate lr
    lr1_1: torch.Tensor, # [b, l, 1] - first layer output lr
    lr2_1: torch.Tensor, # [b, l, 1] - first layer hidden lr
    lr0_2: torch.Tensor, # [b, l, 1] - second layer gate lr
    lr1_2: torch.Tensor, # [b, l, 1] - second layer output lr
    lr2_2: torch.Tensor, # [b, l, 1] - second layer hidden lr
    chunk_size: int = 2048,
    use_muon: bool = False,
    momentum_1: torch.Tensor = None, # [b, s, 1] - momentum for first layer
    momentum_2: torch.Tensor = None, # [b, s, 1] - momentum for second layer
):
    """
    CORRECTED 2-layer residual SwiGLU TTT function with critical bug fixes.
    
    ### KEY BUG FIXES:
    1. Correct negative dot product loss gradient: -vi instead of (output - vi)
    2. Proper residual connection backprop: accumulate gradients correctly
    3. Efficient forward pass: single computation, cache activations
    4. Clean gradient calculations: direct dw computation
    
    Implements: f(x) = SwiGLU_2(x + SwiGLU_1(x))
    
    Args:
        w0_1, w1_1, w2_1: First SwiGLU layer weights [b, *, *] 
        w0_2, w1_2, w2_2: Second SwiGLU layer weights [b, *, *]
        q, k, v: Query, key, value tensors [b, l, d]
        lr*_*: Per-token learning rates for each weight matrix [b, l, 1]
        chunk_size: Size of processing chunks
        use_muon: Whether to use Muon optimizer
        momentum_*: Optional momentum terms for each layer
        
    Returns:
        output: [b, l, d_out] - Output after applying 2-layer residual SwiGLU TTT
    """
    
    # Store original norms for post-update normalization
    w0_1_norm = w0_1.norm(dim=2, keepdim=True)
    w1_1_norm = w1_1.norm(dim=2, keepdim=True)  
    w2_1_norm = w2_1.norm(dim=2, keepdim=True)
    w0_2_norm = w0_2.norm(dim=2, keepdim=True)
    w1_2_norm = w1_2.norm(dim=2, keepdim=True)
    w2_2_norm = w2_2.norm(dim=2, keepdim=True)

    # Initialize momentum buffers if needed
    if momentum_1 is not None:
        dw0_1_momentum = torch.zeros_like(w0_1)
        dw1_1_momentum = torch.zeros_like(w1_1)
        dw2_1_momentum = torch.zeros_like(w2_1)
        
    if momentum_2 is not None:
        dw0_2_momentum = torch.zeros_like(w0_2)
        dw1_2_momentum = torch.zeros_like(w1_2)
        dw2_2_momentum = torch.zeros_like(w2_2)

    # Transpose inputs once for bmm compatibility
    q = q.transpose(1, 2)  # [b, d_in, l]
    v = v.transpose(1, 2)  # [b, d_out, l]

    output = torch.zeros_like(v)
    seq_len = k.shape[1]
    e_index = 0
    
    # Process sequence in chunks
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size

        # Extract current chunk
        ki = k[:, s_index:e_index, :]  # [b, l, d_in]
        vi = v[:, :, s_index:e_index]  # [b, d_out, l]
        qi = q[:, :, s_index:e_index]  # [b, d_in, l]
        
        # Extract learning rates for current chunk
        lr0_1i = lr0_1[:, s_index:e_index, :]  # [b, l, 1]
        lr1_1i = lr1_1[:, s_index:e_index, :]  # [b, l, 1]
        lr2_1i = lr2_1[:, s_index:e_index, :]  # [b, l, 1]
        lr0_2i = lr0_2[:, s_index:e_index, :]  # [b, l, 1]
        lr1_2i = lr1_2[:, s_index:e_index, :]  # [b, l, 1]
        lr2_2i = lr2_2[:, s_index:e_index, :]  # [b, l, 1]

        # BUG FIX #3: EFFICIENT FORWARD PASS - Compute once, cache activations
        # Transform ki for bmm operations
        ki_t = ki.transpose(1, 2)  # [b, d_in, l]
        
        # === LAYER 1: Forward with Keys (for gradient computation) ===
        gate_1_k_pre = torch.bmm(w0_1, ki_t)  # [b, d_h, l]
        gate_1_k = F.silu(gate_1_k_pre, inplace=False)  # [b, d_h, l]
        hidden_1_k = torch.bmm(w2_1, ki_t)  # [b, d_h, l]
        z_1_k = gate_1_k * hidden_1_k  # [b, d_h, l]
        v_hat_1_k = torch.bmm(w1_1, z_1_k)  # [b, d_in, l]
        
        # === RESIDUAL CONNECTION ===
        k_2 = ki_t + v_hat_1_k  # [b, d_in, l]
        
        # === LAYER 2: Forward with Keys (for gradient computation) ===
        gate_2_k_pre = torch.bmm(w0_2, k_2)  # [b, d_h, l]
        gate_2_k = F.silu(gate_2_k_pre, inplace=False)  # [b, d_h, l]
        hidden_2_k = torch.bmm(w2_2, k_2)  # [b, d_h, l]
        z_2_k = gate_2_k * hidden_2_k  # [b, d_h, l]
        
        # === FORWARD PASS with Queries (for model output) ===
        # Layer 1 with queries
        gate_1_q = F.silu(torch.bmm(w0_1, qi), inplace=False)  # [b, d_h, l]
        hidden_1_q = torch.bmm(w2_1, qi)  # [b, d_h, l]
        v_hat_1_q = torch.bmm(w1_1, gate_1_q * hidden_1_q)  # [b, d_in, l]
        
        # Residual connection with queries
        q_2 = qi + v_hat_1_q  # [b, d_in, l]
        
        # Layer 2 with queries  
        gate_2_q = F.silu(torch.bmm(w0_2, q_2), inplace=False)  # [b, d_h, l]
        hidden_2_q = torch.bmm(w2_2, q_2)  # [b, d_h, l]
        final_output = torch.bmm(w1_2, gate_2_q * hidden_2_q)  # [b, d_out, l]
        
        # Store output
        output[:, :, s_index:e_index] = final_output

        # === BACKWARD PASS (Manual Gradient Calculation) ===
        
        # BUG FIX #1: CORRECT LOSS GRADIENT - Use negative dot product loss
        # Instead of MSE gradient: (output - target), use: -target
        grad_final = -vi  # [b, d_out, l] - CRITICAL FIX!
        
        # === Backprop through Layer 2 ===
        # Gradient through w1_2
        dw1_2 = torch.bmm(grad_final, (z_2_k.transpose(1, 2) * lr1_2i).type_as(grad_final))
        
        # Gradient through z_2_k (gate_2_k * hidden_2_k)
        grad_z2 = torch.bmm(w1_2.transpose(1, 2), grad_final)  # [b, d_h, l]
        
        grad_gate_2 = grad_z2 * hidden_2_k  # [b, d_h, l]
        grad_hidden_2 = grad_z2 * gate_2_k  # [b, d_h, l]
        
        # Gradient through silu activation
        grad_gate_2_pre = silu_backprop(grad_gate_2, gate_2_k_pre)  # [b, d_h, l]
        
        # Gradients for w0_2 and w2_2
        dw0_2 = torch.bmm(grad_gate_2_pre, (k_2.transpose(1, 2) * lr0_2i).type_as(grad_gate_2_pre))
        dw2_2 = torch.bmm(grad_hidden_2, (k_2.transpose(1, 2) * lr2_2i).type_as(grad_hidden_2))
        
        # Gradient flowing back to k_2 (input to layer 2)
        grad_k2 = (torch.bmm(w0_2.transpose(1, 2), grad_gate_2_pre) + 
                   torch.bmm(w2_2.transpose(1, 2), grad_hidden_2))  # [b, d_in, l]
        
        # === Backprop through Residual Connection ===
        # BUG FIX #2: CORRECT RESIDUAL BACKPROP - Accumulate gradients properly
        # k_2 = ki_t + v_hat_1_k, so gradient flows to BOTH paths
        grad_ki_t_from_residual = grad_k2  # [b, d_in, l] - direct path
        grad_v_hat_1 = grad_k2  # [b, d_in, l] - through layer 1
        
        # === Backprop through Layer 1 ===
        # Gradient through w1_1
        dw1_1 = torch.bmm(grad_v_hat_1, (z_1_k.transpose(1, 2) * lr1_1i).type_as(grad_v_hat_1))
        
        # Gradient through z_1_k (gate_1_k * hidden_1_k) 
        grad_z1 = torch.bmm(w1_1.transpose(1, 2), grad_v_hat_1)  # [b, d_h, l]
        
        grad_gate_1 = grad_z1 * hidden_1_k  # [b, d_h, l]
        grad_hidden_1 = grad_z1 * gate_1_k  # [b, d_h, l]
        
        # Gradient through silu activation
        grad_gate_1_pre = silu_backprop(grad_gate_1, gate_1_k_pre)  # [b, d_h, l]
        
        # Gradients for w0_1 and w2_1
        dw0_1 = torch.bmm(grad_gate_1_pre, (ki_t.transpose(1, 2) * lr0_1i).type_as(grad_gate_1_pre))
        dw2_1 = torch.bmm(grad_hidden_1, (ki_t.transpose(1, 2) * lr2_1i).type_as(grad_hidden_1))
        
        # Note: We could compute grad_ki_t from layer 1, but we don't need it for weight updates
        # The key insight is that gradients for the weights are computed correctly now

        # Apply momentum if enabled
        if momentum_1 is not None:
            m_1i = momentum_1[:, s_index:e_index, :].mean(dim=1, keepdim=True)  # [b, 1, 1]
            
            dw0_1 = dw0_1 + dw0_1_momentum * m_1i
            dw1_1 = dw1_1 + dw1_1_momentum * m_1i  
            dw2_1 = dw2_1 + dw2_1_momentum * m_1i
            
            dw0_1_momentum = dw0_1
            dw1_1_momentum = dw1_1
            dw2_1_momentum = dw2_1
            
        if momentum_2 is not None:
            m_2i = momentum_2[:, s_index:e_index, :].mean(dim=1, keepdim=True)  # [b, 1, 1]
            
            dw0_2 = dw0_2 + dw0_2_momentum * m_2i
            dw1_2 = dw1_2 + dw1_2_momentum * m_2i
            dw2_2 = dw2_2 + dw2_2_momentum * m_2i
            
            dw0_2_momentum = dw0_2
            dw1_2_momentum = dw1_2 
            dw2_2_momentum = dw2_2

        # Apply Muon optimizer if enabled
        if use_muon:
            dw0_1 = zeropower_via_newtonschulz5(dw0_1)
            dw1_1 = zeropower_via_newtonschulz5(dw1_1)
            dw2_1 = zeropower_via_newtonschulz5(dw2_1)
            dw0_2 = zeropower_via_newtonschulz5(dw0_2)
            dw1_2 = zeropower_via_newtonschulz5(dw1_2)
            dw2_2 = zeropower_via_newtonschulz5(dw2_2)

        # Update fast weights
        w0_1 = w0_1 + dw0_1
        w1_1 = w1_1 + dw1_1
        w2_1 = w2_1 + dw2_1
        w0_2 = w0_2 + dw0_2
        w1_2 = w1_2 + dw1_2
        w2_2 = w2_2 + dw2_2

        # Apply normalization (preserve original norms)
        w0_1 = w0_1 / (w0_1.norm(dim=2, keepdim=True) + 1e-5) * w0_1_norm
        w1_1 = w1_1 / (w1_1.norm(dim=2, keepdim=True) + 1e-5) * w1_1_norm
        w2_1 = w2_1 / (w2_1.norm(dim=2, keepdim=True) + 1e-5) * w2_1_norm
        w0_2 = w0_2 / (w0_2.norm(dim=2, keepdim=True) + 1e-5) * w0_2_norm
        w1_2 = w1_2 / (w1_2.norm(dim=2, keepdim=True) + 1e-5) * w1_2_norm
        w2_2 = w2_2 / (w2_2.norm(dim=2, keepdim=True) + 1e-5) * w2_2_norm
        
    # Process final chunk (no weight updates)
    s_index = e_index
    e_index = seq_len

    qi = q[:, :, s_index:e_index]
    
    # Apply final weights to last chunk
    # First SwiGLU layer
    gate_1 = F.silu(torch.bmm(w0_1, qi), inplace=False)
    hidden_1 = torch.bmm(w2_1, qi)
    swiglu_1_out = torch.bmm(w1_1, gate_1 * hidden_1)
    
    # Residual connection
    residual_input = qi + swiglu_1_out
    
    # Second SwiGLU layer
    gate_2 = F.silu(torch.bmm(w0_2, residual_input), inplace=False)
    hidden_2 = torch.bmm(w2_2, residual_input)
    final_output = torch.bmm(w1_2, gate_2 * hidden_2)
    
    output[:, :, s_index:e_index] = final_output

    return output.transpose(1, 2)  # [b, l, d_out]


def block_causal_lact_r2_residual_swiglu(
    # First layer weights
    w0_1: torch.Tensor,  # [b, d_h, d_in]
    w1_1: torch.Tensor,  # [b, d_in, d_h] - note d_in for residual connection
    w2_1: torch.Tensor,  # [b, d_h, d_in]
    # Second layer weights  
    w0_2: torch.Tensor,  # [b, d_h, d_in]
    w1_2: torch.Tensor,  # [b, d_out, d_h]
    w2_2: torch.Tensor,  # [b, d_h, d_in]
    # Inputs
    q: torch.Tensor,     # [b, l, d_in]
    k: torch.Tensor,     # [b, l, d_in]  
    v: torch.Tensor,     # [b, l, d_out]
    # Learning rates for each layer
    lr0_1: torch.Tensor, # [b, l, 1] - first layer gate lr
    lr1_1: torch.Tensor, # [b, l, 1] - first layer output lr
    lr2_1: torch.Tensor, # [b, l, 1] - first layer hidden lr
    lr0_2: torch.Tensor, # [b, l, 1] - second layer gate lr
    lr1_2: torch.Tensor, # [b, l, 1] - second layer output lr
    lr2_2: torch.Tensor, # [b, l, 1] - second layer hidden lr
    chunk_size: int = 2048,
    use_muon: bool = False,
    momentum_1: torch.Tensor = None, # [b, s, 1] - momentum for first layer
    momentum_2: torch.Tensor = None, # [b, s, 1] - momentum for second layer
):
    """
    2-layer residual SwiGLU TTT function with causal block processing.
    
    *** UPDATED: Uses CORRECTED implementation to fix critical bugs ***
    
    Implements: f(x) = SwiGLU_2(x + SwiGLU_1(x))
    
    Each SwiGLU block: SwiGLU(x) = W1 @ (silu(W0 @ x) * (W2 @ x))
    
    The function processes the sequence in chunks, applying test-time training:
    1. Use current fast weights to compute output for queries in current chunk
    2. Compute gradients from keys/values in current chunk  
    3. Update fast weights for next chunk
    
    Args:
        w0_1, w1_1, w2_1: First SwiGLU layer weights [b, *, *] 
        w0_2, w1_2, w2_2: Second SwiGLU layer weights [b, *, *]
        q, k, v: Query, key, value tensors [b, l, d]
        lr*_*: Per-token learning rates for each weight matrix [b, l, 1]
        chunk_size: Size of processing chunks
        use_muon: Whether to use Muon optimizer
        momentum_*: Optional momentum terms for each layer
        
    Returns:
        output: [b, l, d_out] - Output after applying 2-layer residual SwiGLU TTT
    """
    # Delegate to the corrected implementation
    return block_causal_lact_r2_residual_swiglu_fixed(
        w0_1, w1_1, w2_1, w0_2, w1_2, w2_2,
        q, k, v, lr0_1, lr1_1, lr2_1, lr0_2, lr1_2, lr2_2,
        chunk_size, use_muon, momentum_1, momentum_2
    )


def prenorm_block_causal_lact_r2_residual_swiglu(
    # First layer weights
    w0_1: torch.Tensor,  # [b, d_h, d_in]
    w1_1: torch.Tensor,  # [b, d_in, d_h] - note d_in for residual connection
    w2_1: torch.Tensor,  # [b, d_h, d_in]
    # Second layer weights  
    w0_2: torch.Tensor,  # [b, d_h, d_in]
    w1_2: torch.Tensor,  # [b, d_out, d_h]
    w2_2: torch.Tensor,  # [b, d_h, d_in]
    # Inputs
    q: torch.Tensor,     # [b, l, d_in]
    k: torch.Tensor,     # [b, l, d_in]  
    v: torch.Tensor,     # [b, l, d_out]
    # Learning rates for each layer
    lr0_1: torch.Tensor, # [b, l, 1] - first layer gate lr
    lr1_1: torch.Tensor, # [b, l, 1] - first layer output lr
    lr2_1: torch.Tensor, # [b, l, 1] - first layer hidden lr
    lr0_2: torch.Tensor, # [b, l, 1] - second layer gate lr
    lr1_2: torch.Tensor, # [b, l, 1] - second layer output lr
    lr2_2: torch.Tensor, # [b, l, 1] - second layer hidden lr
    chunk_size: int = 2048,
    use_muon: bool = False,
    momentum_1: torch.Tensor = None, # [b, s, 1] - momentum for first layer
    momentum_2: torch.Tensor = None, # [b, s, 1] - momentum for second layer
):
    """
    Prenorm version of 2-layer residual SwiGLU TTT function.
    
    Like the 1-layer prenorm version, this separates the "main" weights that accumulate
    updates from the normalized weights used in forward computations.
    
    *** UPDATED: Uses CORRECTED implementation with same bug fixes as post-norm ***
    
    Implements: f(x) = SwiGLU_2(x + SwiGLU_1(x)) with prenorm TTT updates
    
    Args: Same as block_causal_lact_r2_residual_swiglu
    
    Returns:
        output: [b, l, d_out] - Output after applying 2-layer residual SwiGLU TTT
    """
    
    # Store original norms for normalization
    w0_1_norm = w0_1.norm(dim=2, keepdim=True)
    w1_1_norm = w1_1.norm(dim=2, keepdim=True)  
    w2_1_norm = w2_1.norm(dim=2, keepdim=True)
    w0_2_norm = w0_2.norm(dim=2, keepdim=True)
    w1_2_norm = w1_2.norm(dim=2, keepdim=True)
    w2_2_norm = w2_2.norm(dim=2, keepdim=True)

    # Separate main weights for update accumulation (key difference from post-norm)
    w0_1_main, w1_1_main, w2_1_main = w0_1, w1_1, w2_1
    w0_2_main, w1_2_main, w2_2_main = w0_2, w1_2, w2_2

    # Initialize momentum buffers if needed
    if momentum_1 is not None:
        dw0_1_momentum = torch.zeros_like(w0_1)
        dw1_1_momentum = torch.zeros_like(w1_1)
        dw2_1_momentum = torch.zeros_like(w2_1)
        
    if momentum_2 is not None:
        dw0_2_momentum = torch.zeros_like(w0_2)
        dw1_2_momentum = torch.zeros_like(w1_2)
        dw2_2_momentum = torch.zeros_like(w2_2)

    # Transpose inputs once for bmm compatibility
    q = q.transpose(1, 2)  # [b, d_in, l]
    v = v.transpose(1, 2)  # [b, d_out, l]

    output = torch.zeros_like(v)
    seq_len = k.shape[1]
    e_index = 0
    
    # Process sequence in chunks
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size

        # Extract current chunk
        ki = k[:, s_index:e_index, :]  # [b, l, d_in]
        vi = v[:, :, s_index:e_index]  # [b, d_out, l]
        qi = q[:, :, s_index:e_index]  # [b, d_in, l]
        
        # Extract learning rates for current chunk
        lr0_1i = lr0_1[:, s_index:e_index, :]  # [b, l, 1]
        lr1_1i = lr1_1[:, s_index:e_index, :]  # [b, l, 1]
        lr2_1i = lr2_1[:, s_index:e_index, :]  # [b, l, 1]
        lr0_2i = lr0_2[:, s_index:e_index, :]  # [b, l, 1]
        lr1_2i = lr1_2[:, s_index:e_index, :]  # [b, l, 1]
        lr2_2i = lr2_2[:, s_index:e_index, :]  # [b, l, 1]

        # EFFICIENT FORWARD PASS - Same logic as post-norm but with normalized weights
        # Transform ki for bmm operations
        ki_t = ki.transpose(1, 2)  # [b, d_in, l]
        
        # === LAYER 1: Forward with Keys (use normalized weights) ===
        gate_1_k_pre = torch.bmm(w0_1, ki_t)  # [b, d_h, l]
        gate_1_k = F.silu(gate_1_k_pre, inplace=False)  # [b, d_h, l]
        hidden_1_k = torch.bmm(w2_1, ki_t)  # [b, d_h, l]
        z_1_k = gate_1_k * hidden_1_k  # [b, d_h, l]
        v_hat_1_k = torch.bmm(w1_1, z_1_k)  # [b, d_in, l]
        
        # === RESIDUAL CONNECTION ===
        k_2 = ki_t + v_hat_1_k  # [b, d_in, l]
        
        # === LAYER 2: Forward with Keys (use normalized weights) ===
        gate_2_k_pre = torch.bmm(w0_2, k_2)  # [b, d_h, l]
        gate_2_k = F.silu(gate_2_k_pre, inplace=False)  # [b, d_h, l]
        hidden_2_k = torch.bmm(w2_2, k_2)  # [b, d_h, l]
        z_2_k = gate_2_k * hidden_2_k  # [b, d_h, l]
        
        # === FORWARD PASS with Queries (use normalized weights) ===
        # Layer 1 with queries
        gate_1_q = F.silu(torch.bmm(w0_1, qi), inplace=False)  # [b, d_h, l]
        hidden_1_q = torch.bmm(w2_1, qi)  # [b, d_h, l]
        v_hat_1_q = torch.bmm(w1_1, gate_1_q * hidden_1_q)  # [b, d_in, l]
        
        # Residual connection with queries
        q_2 = qi + v_hat_1_q  # [b, d_in, l]
        
        # Layer 2 with queries  
        gate_2_q = F.silu(torch.bmm(w0_2, q_2), inplace=False)  # [b, d_h, l]
        hidden_2_q = torch.bmm(w2_2, q_2)  # [b, d_h, l]
        final_output = torch.bmm(w1_2, gate_2_q * hidden_2_q)  # [b, d_out, l]
        
        # Store output
        output[:, :, s_index:e_index] = final_output

        # === BACKWARD PASS - Same gradient computation as post-norm ===
        
        # CORRECT LOSS GRADIENT - Use negative dot product loss
        grad_final = -vi  # [b, d_out, l] - CRITICAL FIX!
        
        # === Backprop through Layer 2 ===
        dw1_2 = torch.bmm(grad_final, (z_2_k.transpose(1, 2) * lr1_2i).type_as(grad_final))
        grad_z2 = torch.bmm(w1_2.transpose(1, 2), grad_final)  # [b, d_h, l]
        
        grad_gate_2 = grad_z2 * hidden_2_k  # [b, d_h, l]
        grad_hidden_2 = grad_z2 * gate_2_k  # [b, d_h, l]
        grad_gate_2_pre = silu_backprop(grad_gate_2, gate_2_k_pre)  # [b, d_h, l]
        
        dw0_2 = torch.bmm(grad_gate_2_pre, (k_2.transpose(1, 2) * lr0_2i).type_as(grad_gate_2_pre))
        dw2_2 = torch.bmm(grad_hidden_2, (k_2.transpose(1, 2) * lr2_2i).type_as(grad_hidden_2))
        
        grad_k2 = (torch.bmm(w0_2.transpose(1, 2), grad_gate_2_pre) + 
                   torch.bmm(w2_2.transpose(1, 2), grad_hidden_2))  # [b, d_in, l]
        
        # === Backprop through Residual Connection ===
        grad_v_hat_1 = grad_k2  # [b, d_in, l] - through layer 1
        
        # === Backprop through Layer 1 ===
        dw1_1 = torch.bmm(grad_v_hat_1, (z_1_k.transpose(1, 2) * lr1_1i).type_as(grad_v_hat_1))
        grad_z1 = torch.bmm(w1_1.transpose(1, 2), grad_v_hat_1)  # [b, d_h, l]
        
        grad_gate_1 = grad_z1 * hidden_1_k  # [b, d_h, l]
        grad_hidden_1 = grad_z1 * gate_1_k  # [b, d_h, l]
        grad_gate_1_pre = silu_backprop(grad_gate_1, gate_1_k_pre)  # [b, d_h, l]
        
        dw0_1 = torch.bmm(grad_gate_1_pre, (ki_t.transpose(1, 2) * lr0_1i).type_as(grad_gate_1_pre))
        dw2_1 = torch.bmm(grad_hidden_1, (ki_t.transpose(1, 2) * lr2_1i).type_as(grad_hidden_1))

        # Apply momentum if enabled - same logic as post-norm
        if momentum_1 is not None:
            m_1i = momentum_1[:, s_index:e_index, :].mean(dim=1, keepdim=True)  # [b, 1, 1]
            
            dw0_1 = dw0_1 + dw0_1_momentum * m_1i
            dw1_1 = dw1_1 + dw1_1_momentum * m_1i  
            dw2_1 = dw2_1 + dw2_1_momentum * m_1i
            
            dw0_1_momentum = dw0_1
            dw1_1_momentum = dw1_1
            dw2_1_momentum = dw2_1
            
        if momentum_2 is not None:
            m_2i = momentum_2[:, s_index:e_index, :].mean(dim=1, keepdim=True)  # [b, 1, 1]
            
            dw0_2 = dw0_2 + dw0_2_momentum * m_2i
            dw1_2 = dw1_2 + dw1_2_momentum * m_2i
            dw2_2 = dw2_2 + dw2_2_momentum * m_2i
            
            dw0_2_momentum = dw0_2
            dw1_2_momentum = dw1_2 
            dw2_2_momentum = dw2_2

        # Apply Muon optimizer if enabled - same as post-norm
        if use_muon:
            dw0_1 = zeropower_via_newtonschulz5(dw0_1)
            dw1_1 = zeropower_via_newtonschulz5(dw1_1)
            dw2_1 = zeropower_via_newtonschulz5(dw2_1)
            dw0_2 = zeropower_via_newtonschulz5(dw0_2)
            dw1_2 = zeropower_via_newtonschulz5(dw1_2)
            dw2_2 = zeropower_via_newtonschulz5(dw2_2)

        # Update MAIN weights (key difference from post-norm)
        w0_1_main = w0_1_main + dw0_1
        w1_1_main = w1_1_main + dw1_1
        w2_1_main = w2_1_main + dw2_1
        w0_2_main = w0_2_main + dw0_2
        w1_2_main = w1_2_main + dw1_2
        w2_2_main = w2_2_main + dw2_2

        # Apply normalization to get normalized weights for next iteration
        # This is the key difference from postnorm - normalize the main weights
        w0_1 = w0_1_main / (w0_1_main.norm(dim=2, keepdim=True) + 1e-5) * w0_1_norm
        w1_1 = w1_1_main / (w1_1_main.norm(dim=2, keepdim=True) + 1e-5) * w1_1_norm
        w2_1 = w2_1_main / (w2_1_main.norm(dim=2, keepdim=True) + 1e-5) * w2_1_norm
        w0_2 = w0_2_main / (w0_2_main.norm(dim=2, keepdim=True) + 1e-5) * w0_2_norm
        w1_2 = w1_2_main / (w1_2_main.norm(dim=2, keepdim=True) + 1e-5) * w1_2_norm
        w2_2 = w2_2_main / (w2_2_main.norm(dim=2, keepdim=True) + 1e-5) * w2_2_norm
        
    # Process final chunk (no weight updates) - same as post-norm
    s_index = e_index
    e_index = seq_len

    qi = q[:, :, s_index:e_index]
    
    # Apply final weights to last chunk
    # First SwiGLU layer
    gate_1 = F.silu(torch.bmm(w0_1, qi), inplace=False)
    hidden_1 = torch.bmm(w2_1, qi)
    swiglu_1_out = torch.bmm(w1_1, gate_1 * hidden_1)
    
    # Residual connection
    residual_input = qi + swiglu_1_out
    
    # Second SwiGLU layer
    gate_2 = F.silu(torch.bmm(w0_2, residual_input), inplace=False)
    hidden_2 = torch.bmm(w2_2, residual_input)
    final_output = torch.bmm(w1_2, gate_2 * hidden_2)
    
    output[:, :, s_index:e_index] = final_output

    return output.transpose(1, 2)  # [b, l, d_out]