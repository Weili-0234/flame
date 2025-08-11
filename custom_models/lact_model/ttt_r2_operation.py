"""
2-layer residual SwiGLU TTT function with all critical bugs fixed.
This addresses all four critical bugs:
- Bug #1: Use correct negative dot product loss gradient
- Bug #2: Correctly accumulate gradients from residual paths
- Bug #3: Eliminate redundant forward pass computation  
- Bug #4: Integrate learning rates directly into gradient calculations
"""

import torch
import torch.nn.functional as F
from .ttt_operation import silu_backprop, l2_norm, zeropower_via_newtonschulz5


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
    CORRECTED 2-layer residual SwiGLU TTT function that fixes all critical bugs:
    
    Bug #1 FIX: Use correct negative dot product loss gradient (-vi)
    Bug #2 FIX: Correctly accumulate gradients from both residual paths  
    Bug #3 FIX: Eliminate redundant forward pass computation
    Bug #4 FIX: Integrate learning rates directly into gradient calculations
    
    Implements: f(x) = SwiGLU_2(x + SwiGLU_1(x)) with proper TTT updates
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

    # Transpose for [B, D, C] convention used in bmm
    q = q.transpose(1, 2)  # [b, d_in, l]
    v = v.transpose(1, 2)  # [b, d_out, l]

    output = torch.zeros_like(v)

    e_index = 0
    seq_len = k.shape[1]
    
    # Process sequence in chunks
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size

        # Extract current chunk
        qi = q[:, :, s_index:e_index]  # [b, d_in, l]
        ki = k[:, s_index:e_index, :].transpose(1, 2)  # [b, d_in, l] 
        vi = v[:, :, s_index:e_index]  # [b, d_out, l]
        
        # Extract learning rates for current chunk
        lr0_1i = lr0_1[:, s_index:e_index, :]  # [b, l, 1]
        lr1_1i = lr1_1[:, s_index:e_index, :]  # [b, l, 1]
        lr2_1i = lr2_1[:, s_index:e_index, :]  # [b, l, 1]
        lr0_2i = lr0_2[:, s_index:e_index, :]  # [b, l, 1]
        lr1_2i = lr1_2[:, s_index:e_index, :]  # [b, l, 1]
        lr2_2i = lr2_2[:, s_index:e_index, :]  # [b, l, 1]

        # =====================================================================
        # FORWARD PASS WITH KEY INPUTS (for backward pass computation)
        # FIX Bug #3: Compute intermediate activations ONCE and reuse them
        # =====================================================================
        
        # First SwiGLU block forward with keys
        gate_1_before_act = torch.bmm(w0_1, ki)  # [b, d_h, l]
        gate_1_act = F.silu(gate_1_before_act)  # [b, d_h, l]
        hidden_1 = torch.bmm(w2_1, ki)  # [b, d_h, l]
        Z1 = gate_1_act * hidden_1  # [b, d_h, l]
        swiglu_1_out = torch.bmm(w1_1, Z1)  # [b, d_in, l]
        
        # Residual connection
        residual_input = ki + swiglu_1_out  # [b, d_in, l]
        
        # Second SwiGLU block forward with keys
        gate_2_before_act = torch.bmm(w0_2, residual_input)  # [b, d_h, l]
        gate_2_act = F.silu(gate_2_before_act)  # [b, d_h, l]
        hidden_2 = torch.bmm(w2_2, residual_input)  # [b, d_h, l]
        Z2 = gate_2_act * hidden_2  # [b, d_h, l]
        final_k_output = torch.bmm(w1_2, Z2)  # [b, d_out, l]
        
        # FORWARD PASS WITH QUERY INPUTS (for actual output)
        # We only need the final output for queries, compute it efficiently
        qi_gate_1 = F.silu(torch.bmm(w0_1, qi)) * torch.bmm(w2_1, qi)  # [b, d_h, l]
        qi_swiglu_1_out = torch.bmm(w1_1, qi_gate_1)  # [b, d_in, l]
        qi_residual = qi + qi_swiglu_1_out  # [b, d_in, l]
        qi_gate_2 = F.silu(torch.bmm(w0_2, qi_residual)) * torch.bmm(w2_2, qi_residual)  # [b, d_h, l]
        qi_final_output = torch.bmm(w1_2, qi_gate_2)  # [b, d_out, l]
        
        output[:, :, s_index:e_index] = qi_final_output

        # =====================================================================
        # BACKWARD PASS (TTT UPDATE)
        # =====================================================================

        # FIX Bug #1: Use correct gradient for NEGATIVE DOT PRODUCT loss
        # The gradient of -f(k)^T * v w.r.t f(k) is -v  
        d_final_output = -vi  # [b, d_out, l] - CORRECTED GRADIENT

        # Backprop through second SwiGLU block
        d_Z2 = torch.bmm(w1_2.transpose(1, 2), d_final_output)  # [b, d_h, l]
        
        # FIX Bug #4: Integrate learning rates directly into gradient calculations
        dw1_2 = torch.bmm(d_final_output, (Z2.transpose(1, 2) * lr1_2i).type_as(d_final_output))
        
        # Continue backprop through second block
        d_gate_2_act = d_Z2 * hidden_2  # [b, d_h, l]
        d_hidden_2 = d_Z2 * gate_2_act  # [b, d_h, l]
        d_gate_2_before_act = silu_backprop(d_gate_2_act, gate_2_before_act)  # [b, d_h, l]
        
        # FIX Bug #4: Direct learning rate integration
        dw0_2 = torch.bmm(d_gate_2_before_act, (residual_input.transpose(1, 2) * lr0_2i).type_as(d_gate_2_before_act))
        dw2_2 = torch.bmm(d_hidden_2, (residual_input.transpose(1, 2) * lr2_2i).type_as(d_hidden_2))
        
        # Gradient flowing back to residual input
        d_residual_input = (torch.bmm(w0_2.transpose(1, 2), d_gate_2_before_act) + 
                           torch.bmm(w2_2.transpose(1, 2), d_hidden_2))  # [b, d_in, l]

        # FIX Bug #2: Correctly handle residual connection gradient flow
        # At residual connection: residual_input = ki + swiglu_1_out
        # Gradient flows back to BOTH paths
        d_swiglu_1_out = d_residual_input  # Gradient to first block output
        d_ki_from_residual = d_residual_input  # Gradient directly to input

        # Backprop through first SwiGLU block
        d_Z1 = torch.bmm(w1_1.transpose(1, 2), d_swiglu_1_out)  # [b, d_h, l]
        
        # FIX Bug #4: Direct learning rate integration
        dw1_1 = torch.bmm(d_swiglu_1_out, (Z1.transpose(1, 2) * lr1_1i).type_as(d_swiglu_1_out))
        
        # Continue backprop through first block
        d_gate_1_act = d_Z1 * hidden_1  # [b, d_h, l]
        d_hidden_1 = d_Z1 * gate_1_act  # [b, d_h, l]
        d_gate_1_before_act = silu_backprop(d_gate_1_act, gate_1_before_act)  # [b, d_h, l]
        
        # FIX Bug #4: Direct learning rate integration
        dw0_1 = torch.bmm(d_gate_1_before_act, (ki.transpose(1, 2) * lr0_1i).type_as(d_gate_1_before_act))
        dw2_1 = torch.bmm(d_hidden_1, (ki.transpose(1, 2) * lr2_1i).type_as(d_hidden_1))
        
        # FIX Bug #2: Correctly sum gradients for the original input
        d_ki_from_swiglu1 = (torch.bmm(w0_1.transpose(1, 2), d_gate_1_before_act) + 
                            torch.bmm(w2_1.transpose(1, 2), d_hidden_1))  # [b, d_in, l]
        
        # Total gradient for ki (this would flow further back if needed)
        d_ki_total = d_ki_from_residual + d_ki_from_swiglu1  # [b, d_in, l]
        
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

        # Update fast weights (note: SGD update, so we subtract gradients)
        w0_1 = w0_1 - dw0_1
        w1_1 = w1_1 - dw1_1
        w2_1 = w2_1 - dw2_1
        w0_2 = w0_2 - dw0_2
        w1_2 = w1_2 - dw1_2
        w2_2 = w2_2 - dw2_2

        # Apply normalization to maintain stability
        w0_1 = l2_norm(w0_1) * w0_1_norm
        w1_1 = l2_norm(w1_1) * w1_1_norm
        w2_1 = l2_norm(w2_1) * w2_1_norm
        w0_2 = l2_norm(w0_2) * w0_2_norm
        w1_2 = l2_norm(w1_2) * w1_2_norm
        w2_2 = l2_norm(w2_2) * w2_2_norm
        
    # Process final chunk (no weight updates)
    s_index = e_index
    e_index = seq_len

    if s_index < e_index:
        qi = q[:, :, s_index:e_index]
        
        # Apply final weights to last chunk
        qi_gate_1 = F.silu(torch.bmm(w0_1, qi)) * torch.bmm(w2_1, qi)
        qi_swiglu_1_out = torch.bmm(w1_1, qi_gate_1)
        qi_residual = qi + qi_swiglu_1_out
        qi_gate_2 = F.silu(torch.bmm(w0_2, qi_residual)) * torch.bmm(w2_2, qi_residual)
        qi_final_output = torch.bmm(w1_2, qi_gate_2)
        
        output[:, :, s_index:e_index] = qi_final_output

    return output.transpose(1, 2)  # [b, l, d_out]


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
    Prenorm version of 2-layer residual SwiGLU TTT with all critical bugs fixed.
    
    This follows the same bug fixes as the postnorm version but updates
    the main weights and then applies normalization.
    
    All four critical bugs are fixed:
    - Bug #1: Use correct negative dot product loss gradient (-vi)
    - Bug #2: Correctly accumulate gradients from residual paths
    - Bug #3: Eliminate redundant forward pass computation  
    - Bug #4: Integrate learning rates directly into gradient calculations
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

    # Initialize momentum terms if using momentum
    if momentum_1 is not None:
        dw0_1_momentum = torch.zeros_like(w0_1)
        dw1_1_momentum = torch.zeros_like(w1_1)
        dw2_1_momentum = torch.zeros_like(w2_1)
        
    if momentum_2 is not None:
        dw0_2_momentum = torch.zeros_like(w0_2)
        dw1_2_momentum = torch.zeros_like(w1_2)
        dw2_2_momentum = torch.zeros_like(w2_2)

    q = q.transpose(1, 2)  # [b, d_in, l]
    v = v.transpose(1, 2)  # [b, d_out, l]

    output = torch.zeros_like(v)

    e_index = 0
    seq_len = k.shape[1]
    
    # Process sequence in chunks  
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size

        # Extract current chunk
        qi = q[:, :, s_index:e_index]
        ki = k[:, s_index:e_index, :].transpose(1, 2) 
        vi = v[:, :, s_index:e_index]
        
        # Extract learning rates for current chunk
        lr0_1i = lr0_1[:, s_index:e_index, :]
        lr1_1i = lr1_1[:, s_index:e_index, :]
        lr2_1i = lr2_1[:, s_index:e_index, :]
        lr0_2i = lr0_2[:, s_index:e_index, :]
        lr1_2i = lr1_2[:, s_index:e_index, :]
        lr2_2i = lr2_2[:, s_index:e_index, :]

        # FORWARD PASS: Apply normalized weights to queries
        
        # First SwiGLU layer (use normalized weights)
        qi_gate_1 = F.silu(torch.bmm(w0_1, qi)) * torch.bmm(w2_1, qi)
        qi_swiglu_1_out = torch.bmm(w1_1, qi_gate_1)
        
        # Residual connection
        qi_residual_input = qi + qi_swiglu_1_out
        
        # Second SwiGLU layer (use normalized weights)
        qi_gate_2 = F.silu(torch.bmm(w0_2, qi_residual_input)) * torch.bmm(w2_2, qi_residual_input)
        qi_final_output = torch.bmm(w1_2, qi_gate_2)
        
        # Store output
        output[:, :, s_index:e_index] = qi_final_output

        # BACKWARD PASS: Compute gradients from keys and values
        # FIX Bug #3: Compute key intermediate activations ONCE
        
        # Forward pass with keys for gradient computation (use normalized weights)
        gate_1_before_act = torch.bmm(w0_1, ki)
        gate_1_act = F.silu(gate_1_before_act)
        hidden_1 = torch.bmm(w2_1, ki)
        Z1 = gate_1_act * hidden_1
        swiglu_1_out = torch.bmm(w1_1, Z1)
        
        # Residual connection
        residual_input = ki + swiglu_1_out
        
        # Second layer forward (use normalized weights)
        gate_2_before_act = torch.bmm(w0_2, residual_input)
        gate_2_act = F.silu(gate_2_before_act)
        hidden_2 = torch.bmm(w2_2, residual_input)
        Z2 = gate_2_act * hidden_2
        final_k_output = torch.bmm(w1_2, Z2)
        
        # Backward pass (all bug fixes applied)
        
        # FIX Bug #1: Use correct gradient for negative dot product loss
        d_final_output = -vi
        
        # Gradient through second layer with direct learning rate integration (Bug #4 fix)
        d_Z2 = torch.bmm(w1_2.transpose(1, 2), d_final_output)
        dw1_2 = torch.bmm(d_final_output, (Z2.transpose(1, 2) * lr1_2i).type_as(d_final_output))
        
        d_gate_2_act = d_Z2 * hidden_2
        d_hidden_2 = d_Z2 * gate_2_act
        d_gate_2_before_act = silu_backprop(d_gate_2_act, gate_2_before_act)
        
        dw0_2 = torch.bmm(d_gate_2_before_act, (residual_input.transpose(1, 2) * lr0_2i).type_as(d_gate_2_before_act))
        dw2_2 = torch.bmm(d_hidden_2, (residual_input.transpose(1, 2) * lr2_2i).type_as(d_hidden_2))
        
        d_residual_input = (torch.bmm(w0_2.transpose(1, 2), d_gate_2_before_act) + 
                           torch.bmm(w2_2.transpose(1, 2), d_hidden_2))
        
        # FIX Bug #2: Correct residual connection gradient flow
        d_swiglu_1_out = d_residual_input
        d_ki_from_residual = d_residual_input
        
        # Gradient through first layer
        d_Z1 = torch.bmm(w1_1.transpose(1, 2), d_swiglu_1_out)
        dw1_1 = torch.bmm(d_swiglu_1_out, (Z1.transpose(1, 2) * lr1_1i).type_as(d_swiglu_1_out))
        
        d_gate_1_act = d_Z1 * hidden_1
        d_hidden_1 = d_Z1 * gate_1_act
        d_gate_1_before_act = silu_backprop(d_gate_1_act, gate_1_before_act)
        
        dw0_1 = torch.bmm(d_gate_1_before_act, (ki.transpose(1, 2) * lr0_1i).type_as(d_gate_1_before_act))
        dw2_1 = torch.bmm(d_hidden_1, (ki.transpose(1, 2) * lr2_1i).type_as(d_hidden_1))
        
        # FIX Bug #2: Sum gradients from both paths
        d_ki_from_swiglu1 = (torch.bmm(w0_1.transpose(1, 2), d_gate_1_before_act) + 
                            torch.bmm(w2_1.transpose(1, 2), d_hidden_1))
        d_ki_total = d_ki_from_residual + d_ki_from_swiglu1

        # Apply momentum if enabled
        if momentum_1 is not None:
            m_1i = momentum_1[:, s_index:e_index, :].mean(dim=1, keepdim=True)
            
            dw0_1 = dw0_1 + dw0_1_momentum * m_1i
            dw1_1 = dw1_1 + dw1_1_momentum * m_1i  
            dw2_1 = dw2_1 + dw2_1_momentum * m_1i
            
            dw0_1_momentum = dw0_1
            dw1_1_momentum = dw1_1
            dw2_1_momentum = dw2_1
            
        if momentum_2 is not None:
            m_2i = momentum_2[:, s_index:e_index, :].mean(dim=1, keepdim=True)
            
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

        # Update MAIN weights (key difference from post-norm)
        w0_1_main = w0_1_main - dw0_1
        w1_1_main = w1_1_main - dw1_1
        w2_1_main = w2_1_main - dw2_1
        w0_2_main = w0_2_main - dw0_2
        w1_2_main = w1_2_main - dw1_2
        w2_2_main = w2_2_main - dw2_2

        # Apply normalization to get normalized weights for next iteration
        w0_1 = l2_norm(w0_1_main) * w0_1_norm
        w1_1 = l2_norm(w1_1_main) * w1_1_norm
        w2_1 = l2_norm(w2_1_main) * w2_1_norm
        w0_2 = l2_norm(w0_2_main) * w0_2_norm
        w1_2 = l2_norm(w1_2_main) * w1_2_norm
        w2_2 = l2_norm(w2_2_main) * w2_2_norm
        
    # Process final chunk (no weight updates)
    s_index = e_index
    e_index = seq_len

    if s_index < e_index:
        qi = q[:, :, s_index:e_index]
        
        # Apply final weights to last chunk
        qi_gate_1 = F.silu(torch.bmm(w0_1, qi)) * torch.bmm(w2_1, qi)
        qi_swiglu_1_out = torch.bmm(w1_1, qi_gate_1)
        qi_residual = qi + qi_swiglu_1_out
        qi_gate_2 = F.silu(torch.bmm(w0_2, qi_residual)) * torch.bmm(w2_2, qi_residual)
        qi_final_output = torch.bmm(w1_2, qi_gate_2)
        
        output[:, :, s_index:e_index] = qi_final_output

    return output.transpose(1, 2)  # [b, l, d_out]
