"""
Debug gradient computation to find the fundamental issue.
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

def reference_forward_and_loss(w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, k, v):
    """Reference forward pass and loss computation."""
    # Forward pass
    # First SwiGLU layer  
    gate_1 = F.silu(torch.bmm(k, w0_1.transpose(-1, -2)))  # (B, S, d_h)
    hidden_1 = torch.bmm(k, w2_1.transpose(-1, -2))  # (B, S, d_h) 
    z_1 = gate_1 * hidden_1  # (B, S, d_h)
    v_hat_1 = torch.bmm(z_1, w1_1.transpose(-1, -2))  # (B, S, d_in)
    
    # Residual connection
    k_2 = k + v_hat_1  # (B, S, d_in)
    
    # Second SwiGLU layer
    gate_2 = F.silu(torch.bmm(k_2, w0_2.transpose(-1, -2)))  # (B, S, d_h)
    hidden_2 = torch.bmm(k_2, w2_2.transpose(-1, -2))  # (B, S, d_h)
    z_2 = gate_2 * hidden_2  # (B, S, d_h)
    predicted_v = torch.bmm(z_2, w1_2.transpose(-1, -2))  # (B, S, d_out)
    
    # Loss computation (negative dot product)
    loss = -torch.sum(predicted_v * v)
    
    return predicted_v, loss

def test_loss_computation():
    """Test loss computation specifically."""
    device = 'cuda:0'
    batch_size, seq_len, d_in = 1, 4, 8  
    d_h, d_out = 16, 8
    
    # Create inputs
    k = torch.randn(batch_size, seq_len, d_in, device=device, dtype=torch.float32)
    v = torch.randn(batch_size, seq_len, d_out, device=device, dtype=torch.float32)
    
    # Create weights with requires_grad=True
    w0_1 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    w1_1 = torch.randn(batch_size, d_in, d_h, device=device, dtype=torch.float32, requires_grad=True)
    w2_1 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    w0_2 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    w1_2 = torch.randn(batch_size, d_out, d_h, device=device, dtype=torch.float32, requires_grad=True)
    w2_2 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    
    print("=== REFERENCE LOSS COMPUTATION ===")
    predicted_v_ref, loss_ref = reference_forward_and_loss(w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, k, v)
    print(f"Reference loss: {loss_ref.item():.6f}")
    print(f"Reference predicted_v norm: {predicted_v_ref.norm().item():.6f}")
    print(f"Target v norm: {v.norm().item():.6f}")
    
    # Compute gradients via autograd
    loss_ref.backward()
    autograd_grads = [w.grad.clone() for w in [w0_1, w1_1, w2_1, w0_2, w1_2, w2_2]]
    
    print(f"\n=== AUTOGRAD GRADIENTS ===")
    for i, grad in enumerate(autograd_grads):
        print(f"Gradient {i} norm: {grad.norm().item():.6f}, max: {grad.abs().max().item():.6f}")
    
    print("\n=== MANUAL IMPLEMENTATION TEST ===")
    # Test manual implementation with tiny learning rate
    manual_weights = [w.detach().clone() for w in [w0_1, w1_1, w2_1, w0_2, w1_2, w2_2]]
    initial_weights = [w.clone() for w in manual_weights]
    
    # Very small learning rate to see gradient effect
    lr_val = 1e-6
    lrs = [torch.full((batch_size, seq_len, 1), lr_val, device=device, dtype=torch.float32) for _ in range(6)]
    
    # Run manual implementation 
    manual_output = block_causal_lact_r2_residual_swiglu_fixed(
        manual_weights[0], manual_weights[1], manual_weights[2],
        manual_weights[3], manual_weights[4], manual_weights[5], 
        k, k, v,  # Use k as both q and k
        lrs[0], lrs[1], lrs[2], lrs[3], lrs[4], lrs[5],
        seq_len, use_muon=False
    )
    
    print(f"Manual output norm: {manual_output.norm().item():.6f}")
    
    # Compute manual gradients from weight changes
    manual_grads = []
    for i, (w_init, w_final) in enumerate(zip(initial_weights, manual_weights)):
        manual_grad = (w_init - w_final) / lr_val
        manual_grads.append(manual_grad)
        print(f"Manual gradient {i} norm: {manual_grad.norm().item():.6f}, max: {manual_grad.abs().max().item():.6f}")
    
    print(f"\n=== GRADIENT COMPARISON ===")
    total_error = 0
    for i, (manual_grad, autograd_grad) in enumerate(zip(manual_grads, autograd_grads)):
        diff = (manual_grad - autograd_grad).abs().max().item()
        rel_diff = diff / (autograd_grad.abs().max().item() + 1e-8)
        print(f"Gradient {i}: absolute diff={diff:.2e}, relative diff={rel_diff:.2e}")
        total_error += diff
        
        if diff > 1e-3:
            print(f"  LARGE ERROR in gradient {i}!")
            print(f"    Autograd sample: {autograd_grad.flatten()[:5]}")
            print(f"    Manual sample:   {manual_grad.flatten()[:5]}")
    
    print(f"\nTotal gradient error: {total_error:.2e}")
    
    if total_error < 1e-3:
        print("✓ Gradients match reasonably well!")
    else:
        print("✗ Gradients have significant errors!")
        
    return total_error < 1e-3

if __name__ == "__main__":
    test_loss_computation()
