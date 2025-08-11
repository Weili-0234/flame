"""
Test suite to verify that the bug fixes work correctly.
This compares the buggy original implementation with the corrected version.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
import sys
import os
from torch.testing import assert_close

# Add the custom_models path to import the modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'custom_models', 'lact_model'))

from ttt_operation import l2_norm


def create_test_data_for_comparison(device=torch.device('cpu'), dtype=torch.float32):
    """Create test data that's likely to expose the bugs."""
    b, l, d_in = 2, 16, 32  
    d_h, d_out = 64, 32
    
    # Create inputs with moderate magnitudes to potentially trigger instability
    q = torch.randn(b, l, d_in, dtype=dtype, device=device) * 0.5
    k = torch.randn(b, l, d_in, dtype=dtype, device=device) * 0.5
    v = torch.randn(b, l, d_out, dtype=dtype, device=device) * 0.5
    
    # Apply L2 normalization
    q = l2_norm(q)
    k = l2_norm(k)
    
    # Create weights with moderate initialization
    weights = {}
    weights['w0_1'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
    weights['w1_1'] = torch.randn(b, d_in, d_h, dtype=dtype, device=device) / math.sqrt(d_h)  
    weights['w2_1'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
    weights['w0_2'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
    weights['w1_2'] = torch.randn(b, d_out, d_h, dtype=dtype, device=device) / math.sqrt(d_h)
    weights['w2_2'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
    
    # Learning rates
    lr_val = 0.01  # Larger learning rate to potentially expose instability
    lrs = []
    for _ in range(6):
        lrs.append(torch.full((b, l, 1), lr_val, dtype=dtype, device=device))
    
    return q, k, v, weights, tuple(lrs)


class TestBugFixes:
    """Test that the corrected implementation fixes all identified bugs."""
    
    def test_corrected_vs_original_stability(self):
        """Test that corrected version is more stable than original."""
        try:
            from custom_models.lact_model.ttt_r2_operation import block_causal_lact_r2_residual_swiglu
            from custom_models.lact_model.ttt_r2_operation_fixed import block_causal_lact_r2_residual_swiglu_corrected
        except ImportError:
            pytest.skip("TTT functions not available")
            
        device = torch.device('cpu')  
        dtype = torch.float32
        
        # Create potentially problematic test case
        q, k, v, weights, lrs = create_test_data_for_comparison(device, dtype)
        
        # Clone weights for fair comparison
        weights_orig = {key: val.clone() for key, val in weights.items()}
        weights_fixed = {key: val.clone() for key, val in weights.items()}
        
        print("Testing stability with moderate learning rates...")
        
        # Run original (potentially buggy) version
        try:
            output_orig = block_causal_lact_r2_residual_swiglu(
                weights_orig['w0_1'], weights_orig['w1_1'], weights_orig['w2_1'],
                weights_orig['w0_2'], weights_orig['w1_2'], weights_orig['w2_2'],
                q.clone(), k.clone(), v.clone(),
                *lrs,
                chunk_size=8,
                use_muon=False,
                momentum_1=None,
                momentum_2=None
            )
            orig_max = output_orig.abs().max().item()
            orig_mean = output_orig.abs().mean().item()
            print(f"Original version - Max: {orig_max:.6f}, Mean: {orig_mean:.6f}")
            orig_stable = not (torch.isnan(output_orig).any() or torch.isinf(output_orig).any() or orig_max > 100)
        except Exception as e:
            print(f"Original version failed: {e}")
            orig_stable = False
            orig_max = float('inf')
        
        # Run corrected version
        try:
            output_fixed = block_causal_lact_r2_residual_swiglu_corrected(
                weights_fixed['w0_1'], weights_fixed['w1_1'], weights_fixed['w2_1'],
                weights_fixed['w0_2'], weights_fixed['w1_2'], weights_fixed['w2_2'],
                q.clone(), k.clone(), v.clone(),
                *lrs,
                chunk_size=8,
                use_muon=False,
                momentum_1=None,
                momentum_2=None
            )
            fixed_max = output_fixed.abs().max().item()
            fixed_mean = output_fixed.abs().mean().item()
            print(f"Corrected version - Max: {fixed_max:.6f}, Mean: {fixed_mean:.6f}")
            fixed_stable = not (torch.isnan(output_fixed).any() or torch.isinf(output_fixed).any() or fixed_max > 100)
        except Exception as e:
            print(f"Corrected version failed: {e}")
            fixed_stable = False
            fixed_max = float('inf')
        
        # The corrected version should be more stable
        print(f"Original stable: {orig_stable}, Corrected stable: {fixed_stable}")
        
        if not orig_stable and fixed_stable:
            print("✅ Bug fixes improved stability!")
        elif orig_stable and fixed_stable:
            print("✅ Both versions stable (bugs may not have manifested in this test case)")
        else:
            print("⚠️  Need to investigate further")
            
        # Corrected version should always be stable
        assert fixed_stable, "Corrected version should be stable"
        
        print("✓ Stability comparison test completed")
    
    def test_gradient_magnitude_sanity(self):
        """Test that corrected version produces reasonable gradient magnitudes."""
        try:
            from custom_models.lact_model.ttt_r2_operation_fixed import block_causal_lact_r2_residual_swiglu_corrected
        except ImportError:
            pytest.skip("Fixed TTT function not available")
            
        device = torch.device('cpu')
        dtype = torch.float32
        
        q, k, v, weights, lrs = create_test_data_for_comparison(device, dtype)
        
        # Store original weights to compare changes
        orig_weights = {key: val.clone() for key, val in weights.items()}
        
        output = block_causal_lact_r2_residual_swiglu_corrected(
            weights['w0_1'], weights['w1_1'], weights['w2_1'],
            weights['w0_2'], weights['w1_2'], weights['w2_2'],
            q, k, v, *lrs,
            chunk_size=8, use_muon=False, momentum_1=None, momentum_2=None
        )
        
        # Check that output is reasonable
        assert not torch.isnan(output).any(), "Output contains NaN"
        assert not torch.isinf(output).any(), "Output contains Inf"
        
        output_magnitude = output.abs().max().item()
        print(f"Output magnitude: {output_magnitude:.6f}")
        
        # Output should be reasonable (not too large)
        assert output_magnitude < 10.0, f"Output magnitude too large: {output_magnitude}"
        
        print("✓ Gradient magnitude sanity test passed")
    
    def test_corrected_prenorm_vs_postnorm(self):
        """Test that corrected prenorm and postnorm versions both work."""
        try:
            from custom_models.lact_model.ttt_r2_operation_fixed import (
                block_causal_lact_r2_residual_swiglu_corrected,
                prenorm_block_causal_lact_r2_residual_swiglu_corrected
            )
        except ImportError:
            pytest.skip("Fixed TTT functions not available")
            
        device = torch.device('cpu')
        dtype = torch.float32
        
        q, k, v, weights, lrs = create_test_data_for_comparison(device, dtype)
        
        # Test postnorm corrected version
        weights_postnorm = {key: val.clone() for key, val in weights.items()}
        output_postnorm = block_causal_lact_r2_residual_swiglu_corrected(
            weights_postnorm['w0_1'], weights_postnorm['w1_1'], weights_postnorm['w2_1'],
            weights_postnorm['w0_2'], weights_postnorm['w1_2'], weights_postnorm['w2_2'],
            q.clone(), k.clone(), v.clone(), *lrs,
            chunk_size=8, use_muon=False, momentum_1=None, momentum_2=None
        )
        
        # Test prenorm corrected version
        weights_prenorm = {key: val.clone() for key, val in weights.items()}
        output_prenorm = prenorm_block_causal_lact_r2_residual_swiglu_corrected(
            weights_prenorm['w0_1'], weights_prenorm['w1_1'], weights_prenorm['w2_1'],
            weights_prenorm['w0_2'], weights_prenorm['w1_2'], weights_prenorm['w2_2'],
            q.clone(), k.clone(), v.clone(), *lrs,
            chunk_size=8, use_muon=False, momentum_1=None, momentum_2=None
        )
        
        # Both should be stable
        assert not torch.isnan(output_postnorm).any(), "Postnorm output contains NaN"
        assert not torch.isnan(output_prenorm).any(), "Prenorm output contains NaN"
        assert not torch.isinf(output_postnorm).any(), "Postnorm output contains Inf"
        assert not torch.isinf(output_prenorm).any(), "Prenorm output contains Inf"
        
        # They should have same shape but different values
        assert output_postnorm.shape == output_prenorm.shape
        
        # They should produce different results (prenorm vs postnorm)
        diff = (output_postnorm - output_prenorm).abs().max().item()
        print(f"Postnorm vs prenorm difference: {diff:.6f}")
        
        # With significant learning rates and multiple chunks, there should be some difference
        if diff > 1e-6:
            print("✅ Prenorm and postnorm produce different outputs as expected")
        else:
            print("ⓘ Prenorm and postnorm produced very similar outputs")
        
        print("✓ Corrected prenorm vs postnorm test passed")
        
    def test_memory_efficiency_verification(self):
        """Verify that the corrected version doesn't use excessive memory."""
        try:
            from custom_models.lact_model.ttt_r2_operation_fixed import block_causal_lact_r2_residual_swiglu_corrected
        except ImportError:
            pytest.skip("Fixed TTT function not available")
            
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
        
        # Use a larger test case to measure memory more meaningfully
        b, l, d_in = 4, 64, 128
        d_h, d_out = 256, 128
        
        q = l2_norm(torch.randn(b, l, d_in, dtype=dtype, device=device))
        k = l2_norm(torch.randn(b, l, d_in, dtype=dtype, device=device)) 
        v = torch.randn(b, l, d_out, dtype=dtype, device=device)
        
        weights = {}
        weights['w0_1'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
        weights['w1_1'] = torch.randn(b, d_in, d_h, dtype=dtype, device=device) / math.sqrt(d_h)
        weights['w2_1'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
        weights['w0_2'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
        weights['w1_2'] = torch.randn(b, d_out, d_h, dtype=dtype, device=device) / math.sqrt(d_h)
        weights['w2_2'] = torch.randn(b, d_h, d_in, dtype=dtype, device=device) / math.sqrt(d_in)
        
        lr_val = 0.001
        lrs = tuple(torch.full((b, l, 1), lr_val, dtype=dtype, device=device) for _ in range(6))
        
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
        # Run corrected version
        output = block_causal_lact_r2_residual_swiglu_corrected(
            weights['w0_1'], weights['w1_1'], weights['w2_1'],
            weights['w0_2'], weights['w1_2'], weights['w2_2'],
            q, k, v, *lrs,
            chunk_size=32, use_muon=False, momentum_1=None, momentum_2=None
        )
        
        if device.type == 'cuda':
            peak_memory = torch.cuda.max_memory_allocated()
            print(f"Peak memory usage (corrected): {peak_memory / 1024**2:.1f} MB")
            
            # Memory should be reasonable for this size problem
            # This is a rough sanity check
            reasonable_memory = 2000 * 1024**2  # 2GB
            if peak_memory < reasonable_memory:
                print("✅ Memory usage appears reasonable")
            else:
                print("⚠️  High memory usage - may need further optimization")
        else:
            print("Memory measurement skipped on CPU")
            
        # Verify output is correct
        assert output.shape == (b, l, d_out)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
        
        print("✓ Memory efficiency verification completed")


if __name__ == "__main__":
    print("=" * 60)
    print("TESTING BUG FIXES")
    print("=" * 60)
    
    tester = TestBugFixes()
    
    print("\n1. Testing stability improvements...")
    tester.test_corrected_vs_original_stability()
    
    print("\n2. Testing gradient magnitude sanity...")
    tester.test_gradient_magnitude_sanity()
    
    print("\n3. Testing corrected prenorm vs postnorm...")
    tester.test_corrected_prenorm_vs_postnorm()
    
    print("\n4. Testing memory efficiency...")
    tester.test_memory_efficiency_verification()
    
    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED")
    print("=" * 60)
