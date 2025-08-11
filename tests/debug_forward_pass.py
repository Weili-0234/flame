"""
Debug forward pass implementation to isolate issues.
"""

import torch
import torch.nn.functional as F
import sys
from pathlib import Path

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

try:
    from custom_models.lact_model.ttt_r2_operation import (
        block_causal_lact_r2_residual_swiglu_fixed,
    )
except ImportError:
    from ttt_r2_operation import (
        block_causal_lact_r2_residual_swiglu_fixed,
    )

torch.set_default_dtype(torch.float32)
torch.manual_seed(42)

def reference_2layer_residual_swiglu_forward_only(w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, x):
    """Pure forward pass reference - no gradients."""
    print(f"Input x shape: {x.shape}")
    print(f"w0_1 shape: {w0_1.shape}, w1_1 shape: {w1_1.shape}, w2_1 shape: {w2_1.shape}")
    print(f"w0_2 shape: {w0_2.shape}, w1_2 shape: {w1_2.shape}, w2_2 shape: {w2_2.shape}")
    
    # First SwiGLU layer  
    gate_1_pre = torch.bmm(x, w0_1.transpose(-1, -2))  # (B, S, d_h)
    gate_1 = F.silu(gate_1_pre)
    hidden_1 = torch.bmm(x, w2_1.transpose(-1, -2))  # (B, S, d_h) 
    z_1 = gate_1 * hidden_1  # (B, S, d_h)
    v_hat_1 = torch.bmm(z_1, w1_1.transpose(-1, -2))  # (B, S, d_in)
    
    print(f"First layer: gate_1 shape {gate_1.shape}, hidden_1 {hidden_1.shape}, z_1 {z_1.shape}, v_hat_1 {v_hat_1.shape}")
    
    # Residual connection
    x_2 = x + v_hat_1  # (B, S, d_in)
    print(f"Residual: x_2 shape {x_2.shape}")
    
    # Second SwiGLU layer
    gate_2_pre = torch.bmm(x_2, w0_2.transpose(-1, -2))  # (B, S, d_h)
    gate_2 = F.silu(gate_2_pre)
    hidden_2 = torch.bmm(x_2, w2_2.transpose(-1, -2))  # (B, S, d_h)
    z_2 = gate_2 * hidden_2  # (B, S, d_h)
    final_output = torch.bmm(z_2, w1_2.transpose(-1, -2))  # (B, S, d_out)
    
    print(f"Second layer: gate_2 shape {gate_2.shape}, hidden_2 {hidden_2.shape}, z_2 {z_2.shape}, final_output {final_output.shape}")
    
    return final_output

def test_forward_pass_comparison():
    """Compare forward passes in detail."""
    device = 'cuda:0'
    batch_size, seq_len, d_in = 1, 4, 8  # Small tensors
    d_h, d_out = 16, 8
    
    # Create test tensors
    x = torch.randn(batch_size, seq_len, d_in, device=device, dtype=torch.float32)
    
    # Create weights with correct shapes
    w0_1 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32)
    w1_1 = torch.randn(batch_size, d_in, d_h, device=device, dtype=torch.float32)
    w2_1 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32)
    w0_2 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32)
    w1_2 = torch.randn(batch_size, d_out, d_h, device=device, dtype=torch.float32)
    w2_2 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32)
    
    print("=== REFERENCE FORWARD PASS ===")
    reference_output = reference_2layer_residual_swiglu_forward_only(
        w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, x
    )
    
    print("\n=== MANUAL IMPLEMENTATION (forward only) ===")
    # Create dummy v for the manual implementation
    v_dummy = torch.zeros(batch_size, seq_len, d_out, device=device, dtype=torch.float32)
    
    # Zero learning rates to prevent weight updates
    zero_lrs = [torch.zeros(batch_size, seq_len, 1, device=device, dtype=torch.float32) for _ in range(6)]
    
    # Clone weights to avoid modifications
    w0_1_copy = w0_1.clone()
    w1_1_copy = w1_1.clone() 
    w2_1_copy = w2_1.clone()
    w0_2_copy = w0_2.clone()
    w1_2_copy = w1_2.clone()
    w2_2_copy = w2_2.clone()
    
    manual_output = block_causal_lact_r2_residual_swiglu_fixed(
        w0_1_copy, w1_1_copy, w2_1_copy, w0_2_copy, w1_2_copy, w2_2_copy,
        x, x, v_dummy,  # Use x as both q and k, dummy v
        zero_lrs[0], zero_lrs[1], zero_lrs[2], zero_lrs[3], zero_lrs[4], zero_lrs[5],
        seq_len, use_muon=False
    )
    
    print(f"Manual output shape: {manual_output.shape}")
    
    # Compare outputs
    diff = (reference_output - manual_output).abs().max().item()
    diff_mean = (reference_output - manual_output).abs().mean().item()
    
    print(f"\n=== COMPARISON ===")
    print(f"Max difference: {diff:.6e}")
    print(f"Mean difference: {diff_mean:.6e}")
    print(f"Reference output norm: {reference_output.norm().item():.6e}")
    print(f"Manual output norm: {manual_output.norm().item():.6e}")
    
    # Print sample values for manual inspection
    print(f"\nReference output [0,0,:5]: {reference_output[0,0,:5]}")
    print(f"Manual output [0,0,:5]:    {manual_output[0,0,:5]}")
    
    if diff < 1e-5:
        print("✓ Forward passes match well!")
    else:
        print("✗ Forward passes differ significantly!")
        
    return diff < 1e-5

if __name__ == "__main__":
    test_forward_pass_comparison()
