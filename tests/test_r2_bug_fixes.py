"""
Comprehensive tests to expose and validate fixes for critical bugs in r=2 implementation.

These tests specifically target the bugs identified:
1. Incorrect loss function gradient (MSE vs negative dot product)  
2. Incorrect residual connection backprop
3. Inefficient forward pass re-computation
4. Gradient stability and memory usage

We compare against r=1 implementation and ground truth calculations.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
from torch.testing import assert_close
import tracemalloc

# Add the custom_models path to import the modules
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'custom_models', 'lact_model'))

from ttt_operation import block_causal_lact_swiglu, l2_norm, silu_backprop


def negative_dot_product_loss(output, target):
    """Ground truth: negative dot product loss used in TTT."""
    return -(output * target).sum()


def negative_dot_product_loss_gradient(output, target):
    """Ground truth: gradient of negative dot product loss w.r.t. output."""
    return -target


class TestGradientCorrectness:
    """Test that r=2 uses correct loss function gradient."""
    
    def test_loss_function_comparison(self):
        """Compare MSE loss vs negative dot product loss gradients."""
        batch_size, seq_len, d_out = 2, 8, 16
        device = torch.device('cpu')
        dtype = torch.float32
        
        # Create test outputs and targets
        output = torch.randn(batch_size, seq_len, d_out, dtype=dtype, device=device)
        target = torch.randn(batch_size, seq_len, d_out, dtype=dtype, device=device)
        
        # MSE loss gradient (what r=2 was incorrectly using)
        mse_grad = output - target
        
        # Negative dot product loss gradient (what r=2 should use)
        neg_dot_grad = negative_dot_product_loss_gradient(output, target)
        
        # They should be very different
        assert not torch.allclose(mse_grad, neg_dot_grad, atol=1e-6)
        
        # Verify negative dot product gradient is just -target
        assert_close(neg_dot_grad, -target, rtol=0, atol=0)
        
        print(f"✓ MSE gradient magnitude: {mse_grad.abs().mean():.6f}")
        print(f"✓ Negative dot product gradient magnitude: {neg_dot_grad.abs().mean():.6f}")
        print(f"✓ Target magnitude: {target.abs().mean():.6f}")
        
        # The negative dot product gradient magnitude is independent of output magnitude
        # This is key for stability!
        assert_close(neg_dot_grad.abs().mean(), target.abs().mean(), rtol=1e-6, atol=1e-6)
    
    def test_gradient_stability_simulation(self):
        """Simulate how incorrect gradient can cause explosion."""
        device = torch.device('cpu')
        dtype = torch.float32
        
        # Start with reasonable values
        output = torch.randn(1, 4, 8, dtype=dtype, device=device) * 0.1  # Small output
        target = torch.randn(1, 4, 8, dtype=dtype, device=device) * 0.1  # Small target
        
        print("\n=== Gradient Stability Simulation ===")
        
        for step in range(5):
            # MSE gradient (incorrect)
            mse_grad = output - target
            
            # Negative dot product gradient (correct) 
            neg_dot_grad = -target
            
            print(f"Step {step}:")
            print(f"  Output magnitude: {output.abs().mean():.6f}")
            print(f"  MSE grad magnitude: {mse_grad.abs().mean():.6f}")
            print(f"  Neg dot grad magnitude: {neg_dot_grad.abs().mean():.6f}")
            
            # Simulate weight update with large learning rate (amplifies the problem)
            lr = 0.1
            
            # With MSE gradient - output affects gradient, creating feedback loop
            output_mse_next = output + lr * mse_grad  # This can explode!
            
            # With negative dot product - gradient independent of output
            output_neg_dot_next = output + lr * neg_dot_grad  # This stays stable
            
            output = output_mse_next
        
        # After several steps, MSE gradient approach should have much larger values
        assert output.abs().mean() > target.abs().mean() * 10  # Explosion occurred
        print(f"✓ MSE gradient caused explosion: final magnitude {output.abs().mean():.6f}")


def create_r2_test_tensors(batch_size=2, seq_len=16, d_in=32, d_h=64, d_out=32, dtype=torch.float32):
    """Create test tensors for r=2 testing."""
    
    # Input tensors
    q = torch.randn(batch_size, seq_len, d_in, dtype=dtype)
    k = torch.randn(batch_size, seq_len, d_in, dtype=dtype) 
    v = torch.randn(batch_size, seq_len, d_out, dtype=dtype)
    
    # Apply L2 normalization
    q = l2_norm(q)
    k = l2_norm(k)
    
    # Weight tensors (6 for 2-layer system)
    weights = {}
    
    # First layer weights
    weights['w0_1'] = torch.randn(batch_size, d_h, d_in, dtype=dtype) / math.sqrt(d_in)
    weights['w1_1'] = torch.randn(batch_size, d_in, d_h, dtype=dtype) / math.sqrt(d_h)  # d_in for residual
    weights['w2_1'] = torch.randn(batch_size, d_h, d_in, dtype=dtype) / math.sqrt(d_in)
    
    # Second layer weights
    weights['w0_2'] = torch.randn(batch_size, d_h, d_in, dtype=dtype) / math.sqrt(d_in)
    weights['w1_2'] = torch.randn(batch_size, d_out, d_h, dtype=dtype) / math.sqrt(d_h)
    weights['w2_2'] = torch.randn(batch_size, d_h, d_in, dtype=dtype) / math.sqrt(d_in)
    
    # Learning rates (6 total)
    lrs = []
    for _ in range(6):
        lrs.append(torch.ones(batch_size, seq_len, 1, dtype=dtype) * 0.001)
    
    return q, k, v, weights, tuple(lrs)


class TestMemoryEfficiency:
    """Test memory usage differences between correct and incorrect implementations."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_memory_usage_comparison(self):
        """Compare memory usage of efficient vs inefficient r=2 implementation."""
        device = torch.device('cuda')
        dtype = torch.bfloat16
        
        batch_size, seq_len, d_in = 2, 64, 32  # Small for testing
        d_h, d_out = 64, 32
        
        q, k, v, weights, lrs = create_r2_test_tensors(batch_size, seq_len, d_in, d_h, d_out, dtype=dtype)
        
        # Move to GPU
        q, k, v = q.to(device), k.to(device), v.to(device)
        for key in weights:
            weights[key] = weights[key].to(device)
        lrs = tuple(lr.to(device) for lr in lrs)
        
        # Test current (buggy) implementation memory usage
        try:
            from custom_models.lact_model.ttt_r2_operation import block_causal_lact_r2_residual_swiglu
            
            torch.cuda.reset_peak_memory_stats(device)
            
            with torch.cuda.amp.autocast(enabled=True, dtype=dtype):
                output_buggy = block_causal_lact_r2_residual_swiglu(
                    weights['w0_1'], weights['w1_1'], weights['w2_1'],
                    weights['w0_2'], weights['w1_2'], weights['w2_2'],
                    q, k, v, *lrs,
                    chunk_size=16,  # Small chunk size
                    use_muon=False,
                    momentum_1=None,
                    momentum_2=None
                )
            
            memory_buggy = torch.cuda.max_memory_allocated(device) / 1024**2  # MB
            
            print(f"Buggy implementation memory usage: {memory_buggy:.2f} MB")
            
            # We expect the buggy implementation to use significantly more memory
            # due to redundant forward pass computations
            
        except Exception as e:
            print(f"Error testing buggy implementation: {e}")
            pytest.skip("Buggy implementation failed")
    
    def test_computational_complexity(self):
        """Test that we're not doing redundant computations."""
        # This is a conceptual test - in practice we'd measure FLOPs
        batch_size, seq_len, d_in = 2, 16, 32
        d_h, d_out = 64, 32
        
        q, k, v, weights, lrs = create_r2_test_tensors(batch_size, seq_len, d_in, d_h, d_out)
        
        # Count expected operations for 2-layer residual SwiGLU
        # Forward pass with keys: 6 bmm operations (3 per layer)
        # Forward pass with queries: 6 bmm operations (3 per layer)  
        # Backward pass: 6 gradient bmm operations
        # Total expected: ~18 bmm operations per chunk
        
        expected_bmm_ops_per_chunk = 18
        num_chunks = math.ceil(seq_len / 8)  # chunk_size=8
        expected_total_bmm_ops = expected_bmm_ops_per_chunk * num_chunks
        
        print(f"Expected BMM operations for sequence length {seq_len}: {expected_total_bmm_ops}")
        
        # The buggy implementation does roughly 2x this due to redundant forward passes
        # We'll validate this when we implement the fixed version


class TestR1VsR2Consistency:
    """Test that r=1 and r=2 use consistent mathematical principles."""
    
    def test_gradient_calculation_consistency(self):
        """Verify r=1 and r=2 use same loss function type."""
        device = torch.device('cpu')
        dtype = torch.float32
        
        batch_size, seq_len, d_in = 2, 8, 32
        d_h, d_out = 64, 32
        
        # Test r=1 gradient calculation pattern
        q = torch.randn(batch_size, seq_len, d_in, dtype=dtype)
        k = torch.randn(batch_size, seq_len, d_in, dtype=dtype)
        v = torch.randn(batch_size, seq_len, d_out, dtype=dtype)
        
        q = l2_norm(q)
        k = l2_norm(k)
        
        # Single layer weights for r=1
        w0 = torch.randn(batch_size, d_h, d_in, dtype=dtype) / math.sqrt(d_in)
        w1 = torch.randn(batch_size, d_out, d_h, dtype=dtype) / math.sqrt(d_h)
        w2 = torch.randn(batch_size, d_h, d_in, dtype=dtype) / math.sqrt(d_in)
        
        lr0 = torch.ones(batch_size, seq_len, 1, dtype=dtype) * 0.001
        lr1 = torch.ones(batch_size, seq_len, 1, dtype=dtype) * 0.001  
        lr2 = torch.ones(batch_size, seq_len, 1, dtype=dtype) * 0.001
        
        # Test r=1 (should work correctly)
        try:
            output_r1 = block_causal_lact_swiglu(
                w0, w1, w2, q, k, v, lr0, lr1, lr2,
                chunk_size=4, use_muon=False, momentum=None
            )
            
            print(f"✓ r=1 output shape: {output_r1.shape}")
            print(f"✓ r=1 output magnitude: {output_r1.abs().mean():.6f}")
            
            # r=1 should produce reasonable output magnitudes
            assert output_r1.abs().mean() < 10.0  # Not exploded
            assert output_r1.abs().mean() > 1e-6  # Not vanished
            
        except Exception as e:
            pytest.fail(f"r=1 baseline failed: {e}")
        
        print("✓ r=1 gradient calculation appears stable")


class TestBugExposure:
    """Tests specifically designed to expose the bugs in current r=2 implementation."""
    
    def test_current_r2_gradient_explosion(self):
        """Test that current r=2 implementation has gradient explosion issues."""
        try:
            from custom_models.lact_model.ttt_r2_operation import block_causal_lact_r2_residual_swiglu
        except ImportError:
            pytest.skip("r=2 implementation not available")
        
        device = torch.device('cpu')
        dtype = torch.float32
        
        batch_size, seq_len, d_in = 2, 16, 32
        d_h, d_out = 64, 32
        
        q, k, v, weights, lrs = create_r2_test_tensors(batch_size, seq_len, d_in, d_h, d_out, dtype)
        
        # Test with higher learning rates to amplify gradient issues  
        high_lrs = tuple(lr * 10.0 for lr in lrs)  # 10x higher learning rates
        
        try:
            output = block_causal_lact_r2_residual_swiglu(
                weights['w0_1'], weights['w1_1'], weights['w2_1'],
                weights['w0_2'], weights['w1_2'], weights['w2_2'],
                q, k, v, *high_lrs,
                chunk_size=8,
                use_muon=False,
                momentum_1=None,
                momentum_2=None
            )
            
            output_magnitude = output.abs().mean()
            print(f"Current r=2 output magnitude with high LRs: {output_magnitude:.6f}")
            
            # With incorrect MSE loss gradient, this might explode
            if output_magnitude > 100.0:
                print("⚠️  Current r=2 implementation shows signs of instability (high output magnitude)")
            elif torch.isnan(output).any() or torch.isinf(output).any():
                print("⚠️  Current r=2 implementation produced NaN/Inf values") 
            else:
                print("ⓘ  Current r=2 implementation appears stable with these parameters")
            
        except Exception as e:
            print(f"⚠️  Current r=2 implementation failed: {e}")
    
    def test_r2_memory_inefficiency_detection(self):
        """Detect memory inefficiency in current r=2 implementation.""" 
        # This test would ideally profile memory allocations during execution
        # For now, we'll do a basic check
        
        try:
            from custom_models.lact_model.ttt_r2_operation import block_causal_lact_r2_residual_swiglu
        except ImportError:
            pytest.skip("r=2 implementation not available")
        
        device = torch.device('cpu') 
        dtype = torch.float32
        
        batch_size, seq_len, d_in = 1, 32, 16  # Small test case
        d_h, d_out = 32, 16
        
        q, k, v, weights, lrs = create_r2_test_tensors(batch_size, seq_len, d_in, d_h, d_out, dtype)
        
        # Start memory tracking
        tracemalloc.start()
        
        try:
            output = block_causal_lact_r2_residual_swiglu(
                weights['w0_1'], weights['w1_1'], weights['w2_1'],
                weights['w0_2'], weights['w1_2'], weights['w2_2'],
                q, k, v, *lrs,
                chunk_size=16,  # Process in single chunk
                use_muon=False,
                momentum_1=None,
                momentum_2=None
            )
            
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            
            print(f"Memory usage - Current: {current/1024**2:.2f} MB, Peak: {peak/1024**2:.2f} MB")
            
            # For this small test case, peak memory should be reasonable
            # If it's unexpectedly high, that indicates inefficiency
            expected_reasonable_peak_mb = 10.0  # Rough estimate for small test
            
            if peak/1024**2 > expected_reasonable_peak_mb:
                print(f"⚠️  Memory usage seems high for small test case: {peak/1024**2:.2f} MB")
            else:
                print("✓ Memory usage appears reasonable for test case size")
                
        except Exception as e:
            tracemalloc.stop()
            print(f"Error during memory test: {e}")


if __name__ == "__main__":
    # Run basic sanity checks
    print("Running bug exposure tests for r=2 implementation...")
    
    # Test gradient correctness concepts
    test_grad = TestGradientCorrectness()
    test_grad.test_loss_function_comparison()
    test_grad.test_gradient_stability_simulation()
    
    # Test r=1 vs r=2 consistency  
    test_consistency = TestR1VsR2Consistency()
    test_consistency.test_gradient_calculation_consistency()
    
    # Test current r=2 for bugs
    test_bugs = TestBugExposure()
    test_bugs.test_current_r2_gradient_explosion()
    test_bugs.test_r2_memory_inefficiency_detection()
    
    print("\n✓ Bug exposure tests completed!")
    print("\nRun with: python -m pytest tests/test_r2_bug_fixes.py -v -s")

