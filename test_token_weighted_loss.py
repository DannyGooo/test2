#!/usr/bin/env python
"""
Test script for Token-Weighted Cross-Entropy Loss implementation

This script verifies that the token-weighted loss is working correctly
by creating synthetic data and testing the loss computation.
"""

import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from loss.token_weighted_loss import TokenWeightedCrossEntropyLoss


def test_basic_functionality():
    """Test basic functionality of the token-weighted loss."""
    print("Testing basic functionality...")

    # Create synthetic data
    batch_size = 2
    seq_len = 10
    vocab_size = 100

    # Create random logits and labels
    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Add some IGNORE_INDEX tokens
    labels[0, 5:] = -100
    labels[1, 8:] = -100

    # Create token frequencies (simulate frequent tokens)
    token_frequencies = np.ones(vocab_size, dtype=np.float32)
    # Make some tokens very frequent (like HTML tags would be)
    frequent_tokens = [10, 20, 30, 40, 50]  # Simulate frequent tokens
    for token_id in frequent_tokens:
        token_frequencies[token_id] = 1000.0  # Very frequent

    # Test different weighting strategies
    strategies = ["inverse_frequency", "logarithmic", "class_balanced"]

    for strategy in strategies:
        print(f"\nTesting {strategy} strategy...")

        # Create loss function
        loss_fn = TokenWeightedCrossEntropyLoss(
            token_weights=None,
            weight_strategy=strategy,
            beta=0.9999,
            smoothing=1.0,
            ignore_index=-100,
            vocab_size=vocab_size
        )

        # Compute weights
        weights = loss_fn.compute_weights_from_frequencies(
            torch.tensor(token_frequencies),
            strategy=strategy,
            normalize=True
        )

        # Update loss function with weights
        loss_fn.update_weights(weights)

        # Compute loss
        loss = loss_fn(logits, labels)

        print(f"  Loss value: {loss.item():.4f}")

        # Check that frequent tokens have lower weights
        for token_id in frequent_tokens:
            weight = weights[token_id].item()
            avg_weight = weights.mean().item()
            print(f"  Token {token_id} weight: {weight:.4f} (avg: {avg_weight:.4f})")
            assert weight < avg_weight, f"Frequent token should have lower weight"

    print("\nBasic functionality test PASSED!")


def test_ignore_index():
    """Test that IGNORE_INDEX tokens are properly ignored."""
    print("\nTesting IGNORE_INDEX handling...")

    batch_size = 2
    seq_len = 10
    vocab_size = 50

    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Set half the labels to IGNORE_INDEX
    labels[:, seq_len//2:] = -100

    # Create loss function
    loss_fn = TokenWeightedCrossEntropyLoss(
        token_weights=torch.ones(vocab_size),
        ignore_index=-100
    )

    # Compute loss
    loss = loss_fn(logits, labels)

    # Loss should be finite and reasonable
    assert torch.isfinite(loss), "Loss should be finite"
    assert loss > 0, "Loss should be positive"

    print(f"  Loss with ignored tokens: {loss.item():.4f}")
    print("  IGNORE_INDEX test PASSED!")


def test_label_smoothing():
    """Test label smoothing functionality."""
    print("\nTesting label smoothing...")

    batch_size = 2
    seq_len = 10
    vocab_size = 50

    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Test with and without label smoothing
    for smoothing in [0.0, 0.1]:
        loss_fn = TokenWeightedCrossEntropyLoss(
            token_weights=torch.ones(vocab_size),
            label_smoothing=smoothing
        )

        loss = loss_fn(logits, labels)
        print(f"  Loss with smoothing={smoothing}: {loss.item():.4f}")

        assert torch.isfinite(loss), "Loss should be finite"
        assert loss > 0, "Loss should be positive"

    print("  Label smoothing test PASSED!")


def test_integration():
    """Test integration with the loss factory."""
    print("\nTesting loss factory integration...")

    from loss import get_loss_function
    from dataclasses import dataclass

    # Create mock training args
    @dataclass
    class MockTrainingArgs:
        loss_type = "token_weighted_ce"
        token_weight_strategy = "inverse_frequency"
        token_weight_beta = 0.9999
        token_weight_smoothing = 1.0
        label_smoothing_factor = 0.1

    args = MockTrainingArgs()
    vocab_size = 100
    token_frequencies = np.random.randint(1, 1000, size=vocab_size)

    # Get loss function from factory
    loss_fn = get_loss_function(
        args,
        token_frequencies=token_frequencies,
        vocab_size=vocab_size
    )

    # Test the loss function
    batch_size = 2
    seq_len = 10
    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))

    loss = loss_fn(logits, labels)

    print(f"  Factory-created loss: {loss.item():.4f}")
    assert torch.isfinite(loss), "Loss should be finite"
    assert loss > 0, "Loss should be positive"

    print("  Loss factory integration test PASSED!")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Token-Weighted Cross-Entropy Loss Test Suite")
    print("=" * 60)

    try:
        test_basic_functionality()
        test_ignore_index()
        test_label_smoothing()
        test_integration()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()