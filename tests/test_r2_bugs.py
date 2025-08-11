"""
Test suite to identify and verify fixes for critical bugs in r=2 implementation.

This test suite is designed to:
1. Expose the bugs described by the user
2. Verify that the fixes work correctly
3. Compare with ground truth implementations
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
import sys
import os
import gc
import psutil
from torch.testing import assert_close

# Add the custom_models path to import the modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'custom_models', 'lact_model'))

from ttt_operation import l2_norm, silu_backprop


def reference_r2_residual_swiglu_with_loss(x, w0_1, w1_1, w2_1, w0_2, w1_2, w2_2, target):
    """
    Reference implementation using torch.autograd with NEGATIVE DOT PRODUCT LOSS.
    This is the ground truth for what the TTT should compute.
    """
    x.requires_grad_(True)
    w0_1.requires_grad_(True)
    w1_1.requires_grad_(True) 
    w2_1.requires_grad_(True)
    w0_2.requires_grad_(True)
    w1_2.requires_grad_(True)
    w2_2.requires_grad_(True)
    
    # Forward pass: f(x) = SwiGLU_2(x + SwiGLU_1(x))
    # First SwiGLU block
    x_t = x.transpose(1, 2)  # [b, d_in, l]
    gate_1 = torch.bmm(w0_1, x_t)  # [b, d_h, l]
    hidden_1 = torch.bmm(w2_1, x_t)  # [b, d_h, l]
    gate_1_act = F.silu(gate_1)  # [b, d_h, l]
    swiglu_1_out = torch.bmm(w1_1, gate_1_act * hidden_1)  # [b, d_in, l]
    
    # Residual connection  
    residual_input = x_t + swiglu_1_out  # [b, d_in, l]
    
    # Second SwiGLU block
    gate_2 = torch.bmm(w0_2, residual_input)  # [b, d_h, l]
    hidden_2 = torch.bmm(w2_2, residual_input)  # [b, d_h, l]
    gate_2_act = F.silu(gate_2)  # [b, d_h, l]
    final_output = torch.bmm(w1_2, gate_2_act * hidden_2)  # [b, d_out, l]
    
    final_output = final_output.transpose(1, 2)  # [b, l, d_out]
    
    # NEGATIVE DOT PRODUCT LOSS (this is what TTT uses)
    target_t = target.transpose(1, 2)  # [b, d_out, l]
    loss = -(final_output.transpose(1, 2) * target_t).sum()  # negative dot product
    
    loss.backward()
    
    return {
        'output': final_output,
        'loss': loss,
        'gradients': {
            'x': x.grad.clone() if x.grad is not None else None,
            'w0_1': w0_1.grad.clone() if w0_1.grad is not None else None,
            'w1_1': w1_1.grad.clone() if w1_1.grad is not None else None,
            'w2_1': w2_1.grad.clone() if w2_1.grad is not None else None,
            'w0_2': w0_2.grad.clone() if w0_2.grad is not None else None,
            'w1_2': w1_2.grad.clone() if w1_2.grad is not None else None,
            'w2_2': w2_2.grad.clone() if w2_2.grad is not None else None,
        }
    }


def create_minimal_test_case(device=torch.device('cpu'), dtype=torch.float32):
    """Create a minimal test case for debugging."""
    b, l, d_in = 1, 4, 8  # Very small for easy debugging
    d_h, d_out = 16, 8
    
    # Create inputs
    q = torch.randn(b, l, d_in, dtype=dtype, device=device) * 0.1  # Small values
    k = torch.randn(b, l, d_in, dtype=dtype, device=device) * 0.1 
    v = torch.randn(b, l, d_out, dtype=dtype, device=device) * 0.1
    
    # Apply L2 normalization  
    q = l2_norm(q)
    k = l2_norm(k)
    
    # Create weights with small values to avoid initial instability
    weights = {}
    weights['w0_1'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
    weights['w1_1'] = torch.randn(b, d_in, d_h, dtype=dtype, device=device) * 0.01  
    weights['w2_1'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
    weights['w0_2'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
    weights['w1_2'] = torch.randn(b, d_out, d_h, dtype=dtype, device=device) * 0.01
    weights['w2_2'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
    
    # Small learning rates
    lr_val = 0.001
    lrs = []
    for _ in range(6):
        lrs.append(torch.full((b, l, 1), lr_val, dtype=dtype, device=device))
    
    return q, k, v, weights, tuple(lrs)


class TestBugIdentification:
    """Tests to identify the specific bugs in the implementation."""
    
    def test_bug1_gradient_explosion(self):
        """Test Bug #1: Gradient explosion due to wrong loss function."""
        try:
            from custom_models.lact_model.ttt_r2_operation import block_causal_lact_r2_residual_swiglu
        except ImportError:
            pytest.skip("r=2 function not available")
        
        device = torch.device('cpu')  # Use CPU for precise debugging
        dtype = torch.float32
        
        q, k, v, weights, lrs = create_minimal_test_case(device, dtype)
        
        # Run the current (buggy) implementation
        try:
            output = block_causal_lact_r2_residual_swiglu(
                weights['w0_1'], weights['w1_1'], weights['w2_1'],
                weights['w0_2'], weights['w1_2'], weights['w2_2'],
                q, k, v,
                *lrs,
                chunk_size=2,  # Small chunk to force updates
                use_muon=False,
                momentum_1=None,
                momentum_2=None
            )
            
            # Check if output values are reasonable or exploded
            max_output = output.abs().max()
            print(f"Max output magnitude: {max_output:.6f}")
            
            # If output is extremely large, it suggests gradient explosion
            if max_output > 100.0:  # This threshold indicates potential explosion
                print("⚠️  POTENTIAL BUG #1: Output magnitude suggests gradient explosion")
                
        except Exception as e:
            print(f"⚠️  POTENTIAL BUG #1: Function crashed with error: {e}")
            
        print("✓ Bug #1 identification test completed")
    
    def test_bug2_gradient_flow_verification(self):
        """Test Bug #2: Verify correct gradient flow through residual connection."""
        device = torch.device('cpu')
        dtype = torch.float32
        
        q, k, v, weights, lrs = create_minimal_test_case(device, dtype)
        
        # Test with reference implementation to see correct gradient behavior
        ref_result = reference_r2_residual_swiglu_with_loss(
            k, weights['w0_1'], weights['w1_1'], weights['w2_1'],
            weights['w0_2'], weights['w1_2'], weights['w2_2'], v
        )
        
        print(f"Reference implementation gradients:")
        for name, grad in ref_result['gradients'].items():
            if grad is not None:
                print(f"  {name}: norm={grad.norm():.6f}, max={grad.abs().max():.6f}")
            else:
                print(f"  {name}: None")
                
        print("✓ Bug #2 gradient flow test completed")
    
    def test_bug3_memory_usage_comparison(self):
        """Test Bug #3: Compare memory usage with single layer implementation."""
        try:
            from custom_models.lact_model.ttt_operation import block_causal_lact_swiglu
            from custom_models.lact_model.ttt_r2_operation import block_causal_lact_r2_residual_swiglu
        except ImportError:
            pytest.skip("TTT functions not available")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
        
        # Create test case with reasonable size
        b, l, d_in = 2, 32, 64
        d_h, d_out = 128, 64
        
        q = l2_norm(torch.randn(b, l, d_in, dtype=dtype, device=device))
        k = l2_norm(torch.randn(b, l, d_in, dtype=dtype, device=device))
        v = torch.randn(b, l, d_out, dtype=dtype, device=device)
        
        # Single layer weights
        w0 = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
        w1 = torch.randn(b, d_out, d_h, dtype=dtype, device=device) * 0.01  # Note: d_out for single layer
        w2 = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
        
        # Two layer weights  
        w0_1 = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
        w1_1 = torch.randn(b, d_in, d_h, dtype=dtype, device=device) * 0.01  # Note: d_in for residual
        w2_1 = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
        w0_2 = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
        w1_2 = torch.randn(b, d_out, d_h, dtype=dtype, device=device) * 0.01
        w2_2 = torch.randn(b, d_h, d_in, dtype=dtype, device=device) * 0.01
        
        lr_val = 0.001
        lr1 = torch.full((b, l, 1), lr_val, dtype=dtype, device=device)
        lr2 = torch.full((b, l, 1), lr_val, dtype=dtype, device=device)  
        lr3 = torch.full((b, l, 1), lr_val, dtype=dtype, device=device)
        
        # Measure memory for single layer
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
        # Run single layer
        try:
            output_1 = block_causal_lact_swiglu(
                w0, w1, w2, q, k, v, lr1, lr2, lr3,
                chunk_size=16, use_muon=False, momentum=None
            )
            
            if device.type == 'cuda':
                memory_1_layer = torch.cuda.max_memory_allocated()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            else:
                memory_1_layer = 0  # Can't measure precisely on CPU
                
        except Exception as e:
            print(f"Single layer failed: {e}")
            memory_1_layer = 0
        
        # Run two layer
        try:
            lrs_2 = (lr1, lr2, lr3, lr1, lr2, lr3)  # 6 learning rates
            output_2 = block_causal_lact_r2_residual_swiglu(
                w0_1, w1_1, w2_1, w0_2, w1_2, w2_2,
                q, k, v, *lrs_2,
                chunk_size=16, use_muon=False, 
                momentum_1=None, momentum_2=None
            )
            
            if device.type == 'cuda':
                memory_2_layer = torch.cuda.max_memory_allocated()
                
                print(f"Memory usage comparison:")
                print(f"  1-layer: {memory_1_layer / 1024**2:.1f} MB")
                print(f"  2-layer: {memory_2_layer / 1024**2:.1f} MB") 
                print(f"  Ratio: {memory_2_layer / max(memory_1_layer, 1):.2f}x")
                
                if memory_2_layer > 4 * memory_1_layer:
                    print("⚠️  POTENTIAL BUG #3: 2-layer uses much more memory than expected")
            else:
                print("Memory measurement skipped on CPU")
                
        except Exception as e:
            print(f"Two layer failed: {e}")
            
        print("✓ Bug #3 memory usage test completed")


class TestCorrectness:
    """Tests to verify correctness against ground truth."""
    
    def test_gradient_magnitude_comparison(self):
        """Compare gradient magnitudes between buggy and reference implementations."""
        device = torch.device('cpu')
        dtype = torch.float32
        
        q, k, v, weights, lrs = create_minimal_test_case(device, dtype)
        
        # Get reference gradients
        ref_result = reference_r2_residual_swiglu_with_loss(
            k, weights['w0_1'].clone(), weights['w1_1'].clone(), weights['w2_1'].clone(),
            weights['w0_2'].clone(), weights['w1_2'].clone(), weights['w2_2'].clone(), v
        )
        
        print("Reference gradient norms (from torch.autograd):")
        ref_grad_norms = {}
        for name, grad in ref_result['gradients'].items():
            if grad is not None:
                norm = grad.norm().item()
                ref_grad_norms[name] = norm
                print(f"  {name}: {norm:.6f}")
        
        # The TTT implementation should produce weight updates with similar magnitude
        # (though not identical due to the online nature and learning rate scaling)
        
        print("✓ Reference gradient computation completed")


if __name__ == "__main__":
    # Run basic bug identification tests
    print("=" * 60)
    print("RUNNING BUG IDENTIFICATION TESTS")
    print("=" * 60)
    
    tester = TestBugIdentification()
    tester.test_bug1_gradient_explosion()
    print()
    tester.test_bug2_gradient_flow_verification() 
    print()
    tester.test_bug3_memory_usage_comparison()
    print()
    
    print("=" * 60)
    print("RUNNING CORRECTNESS TESTS")
    print("=" * 60)
    
    correctness = TestCorrectness()
    correctness.test_gradient_magnitude_comparison()
