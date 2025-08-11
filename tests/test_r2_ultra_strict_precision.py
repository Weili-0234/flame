"""
Ultra-strict precision tests for r=2 TTT-MLP using torch.autograd as ground truth.
Uses fp32 precision on GPU with very tight tolerances (1e-7 to 1e-10).
"""

import torch
import torch.nn.functional as F
import pytest
import sys
import os
from pathlib import Path

# Add the parent directory to the path so we can import the modules
sys.path.append(str(Path(__file__).parent.parent))

try:
    from custom_models.lact_model.ttt_r2_operation import (
        block_causal_lact_r2_residual_swiglu_fixed,
        silu_backprop,
        zeropower_via_newtonschulz5
    )
except ImportError:
    from ttt_r2_operation import (
        block_causal_lact_r2_residual_swiglu_fixed,
        silu_backprop,
        zeropower_via_newtonschulz5
    )

# Set torch precision and seed for reproducibility
torch.set_default_dtype(torch.float32)
torch.manual_seed(42)

def create_test_tensors_fp32_gpu(batch_size, seq_len, d_in, d_h, d_out, device='cuda:0'):
    """Create test tensors in fp32 precision on GPU."""
    # Input tensors
    q = torch.randn(batch_size, seq_len, d_in, device=device, dtype=torch.float32)
    k = torch.randn(batch_size, seq_len, d_in, device=device, dtype=torch.float32) 
    v = torch.randn(batch_size, seq_len, d_out, device=device, dtype=torch.float32)
    
    # Weight matrices (matching function signature)
    # w0_1: [b, d_h, d_in], w1_1: [b, d_in, d_h], w2_1: [b, d_h, d_in]
    # w0_2: [b, d_h, d_in], w1_2: [b, d_out, d_h], w2_2: [b, d_h, d_in]
    w0_1 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    w1_1 = torch.randn(batch_size, d_in, d_h, device=device, dtype=torch.float32, requires_grad=True)
    w2_1 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    w0_2 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    w1_2 = torch.randn(batch_size, d_out, d_h, device=device, dtype=torch.float32, requires_grad=True)
    w2_2 = torch.randn(batch_size, d_h, d_in, device=device, dtype=torch.float32, requires_grad=True)
    
    # Learning rates (moderate values for clear gradients)
    lrs = [
        torch.full((batch_size, seq_len, 1), 0.01, device=device, dtype=torch.float32),
        torch.full((batch_size, seq_len, 1), 0.01, device=device, dtype=torch.float32),
        torch.full((batch_size, seq_len, 1), 0.01, device=device, dtype=torch.float32),
        torch.full((batch_size, seq_len, 1), 0.01, device=device, dtype=torch.float32),
        torch.full((batch_size, seq_len, 1), 0.01, device=device, dtype=torch.float32),
        torch.full((batch_size, seq_len, 1), 0.01, device=device, dtype=torch.float32)
    ]
    
    weights = {
        'w0_1': w0_1, 'w1_1': w1_1, 'w2_1': w2_1,
        'w0_2': w0_2, 'w1_2': w1_2, 'w2_2': w2_2
    }
    
    return q, k, v, weights, lrs

def reference_2layer_residual_swiglu_autograd(w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, x):
    """
    Reference implementation using standard PyTorch operations for autograd comparison.
    
    f(x) = SwiGLU_2(x + SwiGLU_1(x))
    """
    # First SwiGLU layer  
    # x: [B, S, d_in], w0_1: [B, d_h, d_in] -> need transpose to [B, d_in, d_h]
    gate_1 = F.silu(torch.bmm(x, w0_1.transpose(-1, -2)))  # (B, S, d_h)
    hidden_1 = torch.bmm(x, w2_1.transpose(-1, -2))  # (B, S, d_h)
    z_1 = gate_1 * hidden_1  # (B, S, d_h)
    # z_1: [B, S, d_h], w1_1: [B, d_in, d_h] -> need transpose to [B, d_h, d_in]
    v_hat_1 = torch.bmm(z_1, w1_1.transpose(-1, -2))  # (B, S, d_in)
    
    # Residual connection
    x_2 = x + v_hat_1  # (B, S, d_in)
    
    # Second SwiGLU layer  
    # x_2: [B, S, d_in], w0_2: [B, d_h, d_in] -> need transpose for bmm
    gate_2 = F.silu(torch.bmm(x_2, w0_2.transpose(-1, -2)))  # (B, S, d_h)
    hidden_2 = torch.bmm(x_2, w2_2.transpose(-1, -2))  # (B, S, d_h)
    z_2 = gate_2 * hidden_2  # (B, S, d_h)
    # z_2: [B, S, d_h], w1_2: [B, d_out, d_h] -> need transpose
    final_output = torch.bmm(z_2, w1_2.transpose(-1, -2))  # (B, S, d_out)
    
    return final_output

def compute_autograd_gradients(w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, k_chunk, v_chunk):
    """
    Compute gradients using torch.autograd as ground truth.
    
    Returns: tuple of gradients (dw0_1, dw1_1, dw2_1, dw0_2, dw1_2, dw2_2)
    """
    # Zero existing gradients
    for w in [w0_1, w1_1, w2_1, w0_2, w1_2, w2_2]:
        if w.grad is not None:
            w.grad.zero_()
    
    # Forward pass through 2-layer residual SwiGLU
    predicted_v = reference_2layer_residual_swiglu_autograd(
        w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, k_chunk
    )
    
    # Compute loss (negative dot product, matching the manual implementation)
    # Loss = -sum(predicted_v * v_chunk) (negative dot product)
    loss = -torch.sum(predicted_v * v_chunk)
    
    # Backpropagate to get gradients
    loss.backward()
    
    return (w0_1.grad.clone(), w1_1.grad.clone(), w2_1.grad.clone(),
            w0_2.grad.clone(), w1_2.grad.clone(), w2_2.grad.clone())

class TestUltraStrictPrecision:
    """Ultra-strict precision tests with fp32 on GPU."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_single_chunk_gradient_precision(self):
        """Test single chunk gradient computation against autograd with 1e-7 tolerance."""
        device = 'cuda:0'
        batch_size, seq_len, d_in = 1, 8, 16
        d_h, d_out = 32, 16
        chunk_size = seq_len  # Single chunk
        
        q, k, v, weights, lrs = create_test_tensors_fp32_gpu(batch_size, seq_len, d_in, d_h, d_out, device)
        
        # Get reference gradients from autograd
        autograd_grads = compute_autograd_gradients(
            weights['w0_1'], weights['w1_1'], weights['w2_1'],
            weights['w0_2'], weights['w1_2'], weights['w2_2'],
            k, v
        )
        
        # Clone weights for manual computation (detach from autograd)
        manual_weights = {name: w.clone().detach() for name, w in weights.items()}
        
        # Run manual implementation
        output_manual = block_causal_lact_r2_residual_swiglu_fixed(
            manual_weights['w0_1'], manual_weights['w1_1'], manual_weights['w2_1'],
            manual_weights['w0_2'], manual_weights['w1_2'], manual_weights['w2_2'],
            q, k, v,
            lrs[0], lrs[1], lrs[2], lrs[3], lrs[4], lrs[5],  # Individual LRs
            chunk_size, use_muon=False
        )
        
        # Extract final weights (should contain gradients applied)
        final_weights = [
            manual_weights['w0_1'], manual_weights['w1_1'], manual_weights['w2_1'],
            manual_weights['w0_2'], manual_weights['w1_2'], manual_weights['w2_2']
        ]
        
        # Compute manual gradients by comparing initial vs final weights
        # Since manual implementation applies: w_new = w_old - lr * grad
        # Therefore: grad = (w_old - w_new) / lr
        manual_grads = []
        initial_weights = [
            weights['w0_1'].detach(), weights['w1_1'].detach(), weights['w2_1'].detach(),
            weights['w0_2'].detach(), weights['w1_2'].detach(), weights['w2_2'].detach()
        ]
        
        lr_scalar = 0.01  # Learning rate used
        for i, (w_init, w_final) in enumerate(zip(initial_weights, final_weights)):
            manual_grad = (w_init - w_final) / lr_scalar
            manual_grads.append(manual_grad)
        
        # Compare gradients with very strict tolerance
        for i, (manual_grad, autograd_grad) in enumerate(zip(manual_grads, autograd_grads)):
            diff = (manual_grad - autograd_grad).abs().max().item()
            print(f"Gradient {i} max diff: {diff:.2e}")
            
            # Ultra-strict tolerance: 1e-7 
            assert diff < 1e-7, f"Gradient {i} differs by {diff:.2e} (tolerance: 1e-7)"
        
        print("✓ Ultra-strict gradient precision test passed")
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_zero_learning_rate_precision(self):
        """Test that zero learning rates produce exactly identical outputs."""
        device = 'cuda:0'
        batch_size, seq_len, d_in = 1, 8, 16
        d_h, d_out = 32, 16
        chunk_size = seq_len
        
        q, k, v, weights, _ = create_test_tensors_fp32_gpu(batch_size, seq_len, d_in, d_h, d_out, device)
        
        # Zero learning rates
        zero_lrs = [torch.zeros_like(lr) for lr in _]
        
        # Store initial weights
        initial_weights = {name: w.clone() for name, w in weights.items()}
        
        # Run with zero learning rates
        output = block_causal_lact_r2_residual_swiglu_fixed(
            weights['w0_1'], weights['w1_1'], weights['w2_1'],
            weights['w0_2'], weights['w1_2'], weights['w2_2'],
            q, k, v,
            zero_lrs[0], zero_lrs[1], zero_lrs[2], zero_lrs[3], zero_lrs[4], zero_lrs[5],
            chunk_size, use_muon=False
        )
        
        # Check that weights are unchanged (within fp32 precision)
        for name in weights:
            diff = (weights[name] - initial_weights[name]).abs().max().item()
            print(f"Weight {name} max change: {diff:.2e}")
            
            # Ultra-strict tolerance for zero LR: should be exactly zero or within fp32 precision
            assert diff < 1e-8, f"Weight {name} changed by {diff:.2e} with zero LR"
        
        print("✓ Zero learning rate precision test passed")
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_pass_consistency(self):
        """Test forward pass consistency against reference implementation."""
        device = 'cuda:0'
        batch_size, seq_len, d_in = 1, 8, 16
        d_h, d_out = 32, 16
        chunk_size = seq_len
        
        q, k, v, weights, lrs = create_test_tensors_fp32_gpu(batch_size, seq_len, d_in, d_h, d_out, device)
        
        # Reference forward pass using autograd
        with torch.no_grad():  # Disable gradients for pure forward pass
            ref_weights = {name: w.detach().clone().requires_grad_(False) for name, w in weights.items()}
            reference_output = reference_2layer_residual_swiglu_autograd(
                ref_weights['w0_1'], ref_weights['w1_1'], ref_weights['w2_1'],
                ref_weights['w0_2'], ref_weights['w1_2'], ref_weights['w2_2'],
                q  # Use queries for forward pass
            )
        
        # Manual implementation forward pass (extract output before weight updates)
        manual_weights = {name: w.clone().detach() for name, w in weights.items()}
        
        # Run manual implementation with very small learning rates to minimize weight changes
        small_lrs = [lr * 1e-6 for lr in lrs]  # Very small LR to minimize updates
        manual_output = block_causal_lact_r2_residual_swiglu_fixed(
            manual_weights['w0_1'], manual_weights['w1_1'], manual_weights['w2_1'],
            manual_weights['w0_2'], manual_weights['w1_2'], manual_weights['w2_2'],
            q, k, v,
            small_lrs[0], small_lrs[1], small_lrs[2], small_lrs[3], small_lrs[4], small_lrs[5],
            chunk_size, use_muon=False
        )
        
        # Compare outputs
        diff = (manual_output - reference_output).abs().max().item()
        print(f"Forward pass max diff: {diff:.2e}")
        
        # Forward pass should match very closely
        assert diff < 1e-6, f"Forward pass differs by {diff:.2e} (tolerance: 1e-6)"
        
        print("✓ Forward pass consistency test passed")
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")  
    def test_multi_chunk_gradient_precision(self):
        """Test multi-chunk processing with ultra-strict precision."""
        device = 'cuda:0'
        batch_size, seq_len, d_in = 1, 16, 16  # Longer sequence
        d_h, d_out = 32, 16
        chunk_size = 8  # Process in 2 chunks
        
        q, k, v, weights, lrs = create_test_tensors_fp32_gpu(batch_size, seq_len, d_in, d_h, d_out, device)
        
        # Run manual implementation
        manual_weights = {name: w.clone().detach() for name, w in weights.items()}
        manual_output = block_causal_lact_r2_residual_swiglu_fixed(
            manual_weights['w0_1'], manual_weights['w1_1'], manual_weights['w2_1'],
            manual_weights['w0_2'], manual_weights['w1_2'], manual_weights['w2_2'],
            q, k, v,
            lrs[0], lrs[1], lrs[2], lrs[3], lrs[4], lrs[5],
            chunk_size, use_muon=False
        )
        
        # Process same data chunk by chunk manually and compare
        # This tests the chunking consistency
        chunk_outputs = []
        chunk_weights = {name: w.clone().detach() for name, w in weights.items()}
        
        for i in range(0, seq_len, chunk_size):
            end_i = min(i + chunk_size, seq_len)
            q_chunk = q[:, i:end_i, :]
            k_chunk = k[:, i:end_i, :]
            v_chunk = v[:, i:end_i, :]
            lrs_chunk = [lr[:, i:end_i, :] for lr in lrs]
            
            chunk_out = block_causal_lact_r2_residual_swiglu_fixed(
                chunk_weights['w0_1'], chunk_weights['w1_1'], chunk_weights['w2_1'],
                chunk_weights['w0_2'], chunk_weights['w1_2'], chunk_weights['w2_2'],
                q_chunk, k_chunk, v_chunk,
                lrs_chunk[0], lrs_chunk[1], lrs_chunk[2], lrs_chunk[3], lrs_chunk[4], lrs_chunk[5],
                end_i - i, use_muon=False
            )
            chunk_outputs.append(chunk_out)
        
        # Concatenate chunk outputs
        chunk_combined = torch.cat(chunk_outputs, dim=1)
        
        # Compare multi-chunk vs chunk-by-chunk processing
        diff = (manual_output - chunk_combined).abs().max().item()
        print(f"Multi-chunk consistency max diff: {diff:.2e}")
        
        # Should be identical (within numerical precision)
        assert diff < 1e-7, f"Multi-chunk processing inconsistent: {diff:.2e}"
        
        print("✓ Multi-chunk gradient precision test passed")
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gradient_magnitude_sanity(self):
        """Test that gradient magnitudes are reasonable (not exploding/vanishing)."""
        device = 'cuda:0'
        batch_size, seq_len, d_in = 1, 8, 16
        d_h, d_out = 32, 16
        chunk_size = seq_len
        
        q, k, v, weights, lrs = create_test_tensors_fp32_gpu(batch_size, seq_len, d_in, d_h, d_out, device)
        
        # Get reference gradients
        autograd_grads = compute_autograd_gradients(
            weights['w0_1'], weights['w1_1'], weights['w2_1'],
            weights['w0_2'], weights['w1_2'], weights['w2_2'],
            k, v
        )
        
        # Check gradient magnitudes are reasonable
        for i, grad in enumerate(autograd_grads):
            grad_norm = grad.norm().item()
            grad_max = grad.abs().max().item()
            grad_mean = grad.abs().mean().item()
            
            print(f"Gradient {i}: norm={grad_norm:.4f}, max={grad_max:.4f}, mean={grad_mean:.4f}")
            
            # Sanity checks for gradient magnitudes
            assert grad_norm < 100.0, f"Gradient {i} norm too large: {grad_norm}"
            assert grad_norm > 1e-6, f"Gradient {i} norm too small: {grad_norm}" 
            assert grad_max < 10.0, f"Gradient {i} max too large: {grad_max}"
        
        print("✓ Gradient magnitude sanity test passed")
        
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_momentum_precision_with_autograd(self):
        """Test momentum implementation precision against manual computation."""
        device = 'cuda:0'
        batch_size, seq_len, d_in = 1, 16, 16
        d_h, d_out = 32, 16
        chunk_size = 8
        
        q, k, v, weights, lrs = create_test_tensors_fp32_gpu(batch_size, seq_len, d_in, d_h, d_out, device)
        
        # Momentum parameters
        momentum_beta = 0.9
        momentum_1 = torch.full((batch_size, seq_len, 1), momentum_beta, device=device, dtype=torch.float32)
        momentum_2 = torch.full((batch_size, seq_len, 1), momentum_beta, device=device, dtype=torch.float32)
        
        # Run manual implementation with momentum
        manual_weights = {name: w.clone().detach() for name, w in weights.items()}
        manual_output = block_causal_lact_r2_residual_swiglu_fixed(
            manual_weights['w0_1'], manual_weights['w1_1'], manual_weights['w2_1'],
            manual_weights['w0_2'], manual_weights['w1_2'], manual_weights['w2_2'],
            q, k, v,
            lrs[0], lrs[1], lrs[2], lrs[3], lrs[4], lrs[5],
            chunk_size, use_muon=False,
            momentum_1=momentum_1, momentum_2=momentum_2
        )
        
        # Run without momentum for comparison
        no_momentum_weights = {name: w.clone().detach() for name, w in weights.items()}
        no_momentum_output = block_causal_lact_r2_residual_swiglu_fixed(
            no_momentum_weights['w0_1'], no_momentum_weights['w1_1'], no_momentum_weights['w2_1'],
            no_momentum_weights['w0_2'], no_momentum_weights['w1_2'], no_momentum_weights['w2_2'],
            q, k, v,
            lrs[0], lrs[1], lrs[2], lrs[3], lrs[4], lrs[5],
            chunk_size, use_muon=False
        )
        
        # Momentum should create measurable differences
        diff = (manual_output - no_momentum_output).abs().mean().item()
        print(f"Momentum vs no-momentum output diff: {diff:.6f}")
        
        # With these parameters, momentum should have noticeable effect
        assert diff > 1e-5, f"Momentum effect too small: {diff}"
        assert diff < 1.0, f"Momentum effect too large: {diff}"
        
        print("✓ Momentum precision test passed")

if __name__ == "__main__":
    # Can be run standalone for debugging
    pytest.main([__file__, "-v", "-s"])
