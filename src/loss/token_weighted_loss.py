"""
Token-Weighted Cross-Entropy Loss Implementation

This module provides a custom cross-entropy loss that weights tokens inversely
to their frequency in the corpus, addressing the issue of frequent tokens
(like HTML tags) dominating gradients and causing format loops.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal
import numpy as np


class TokenWeightedCrossEntropyLoss(nn.Module):
    """
    Token-Weighted Cross-Entropy Loss

    Weights each token's loss contribution inversely to its frequency in the corpus,
    preventing frequent tokens from dominating the gradients.

    Args:
        token_weights: Pre-computed weights for each token in vocabulary
        weight_strategy: Strategy for computing weights from frequencies
        beta: Beta parameter for class-balanced weighting
        smoothing: Smoothing factor to prevent division by zero
        ignore_index: Token ID to ignore in loss computation (typically -100)
        label_smoothing: Label smoothing factor (0.0 = no smoothing)
        reduction: Loss reduction method ('mean', 'sum', or 'none')
    """

    def __init__(
        self,
        token_weights: Optional[torch.Tensor] = None,
        weight_strategy: Literal["inverse_frequency", "logarithmic", "class_balanced"] = "inverse_frequency",
        beta: float = 0.9999,
        smoothing: float = 1.0,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        vocab_size: Optional[int] = None
    ):
        super().__init__()

        self.weight_strategy = weight_strategy
        self.beta = beta
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.vocab_size = vocab_size

        # Register token weights as a buffer so they're moved to GPU with model
        if token_weights is not None:
            self.register_buffer('token_weights', token_weights)
        else:
            self.register_buffer('token_weights', None)

    @staticmethod
    def compute_weights_from_frequencies(
        frequencies: torch.Tensor,
        strategy: str = "inverse_frequency",
        beta: float = 0.9999,
        smoothing: float = 1.0,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Compute token weights from frequency counts.

        Args:
            frequencies: Token frequency counts (shape: [vocab_size])
            strategy: Weighting strategy to use
            beta: Beta parameter for class-balanced weighting
            smoothing: Smoothing factor to prevent division by zero
            normalize: Whether to normalize weights to have mean=1

        Returns:
            Token weights (shape: [vocab_size])
        """
        # Add smoothing to prevent division by zero
        freq_smoothed = frequencies + smoothing

        if strategy == "inverse_frequency":
            # Inverse square root frequency weighting
            # This provides a good balance between suppressing frequent tokens
            # and not over-penalizing them
            weights = 1.0 / torch.sqrt(freq_smoothed)

        elif strategy == "logarithmic":
            # Logarithmic weighting - gentler suppression of frequent tokens
            weights = 1.0 / torch.log(1.0 + freq_smoothed)

        elif strategy == "class_balanced":
            # Class-balanced weighting inspired by focal loss
            # Effective number of samples
            effective_num = 1.0 - torch.pow(beta, frequencies)
            weights = (1.0 - beta) / (effective_num + 1e-8)

        else:
            raise ValueError(f"Unknown weighting strategy: {strategy}")

        # Normalize weights to maintain loss scale
        if normalize:
            # Normalize so mean weight is 1.0
            weights = weights / weights.mean()

        return weights

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        token_frequencies: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute token-weighted cross-entropy loss.

        Args:
            logits: Model predictions (shape: [batch_size, seq_len, vocab_size])
            labels: Ground truth labels (shape: [batch_size, seq_len])
            token_frequencies: Optional token frequencies for dynamic weight computation

        Returns:
            Weighted loss value
        """
        # Get vocab size from logits if not provided
        vocab_size = logits.size(-1)
        if self.vocab_size is None:
            self.vocab_size = vocab_size

        # Flatten logits and labels for loss computation
        shift_logits = logits.contiguous()
        shift_labels = labels.contiguous()

        # Reshape for cross-entropy
        shift_logits = shift_logits.view(-1, vocab_size)
        shift_labels = shift_labels.view(-1)

        # Compute token weights if frequencies are provided dynamically
        if token_frequencies is not None and self.token_weights is None:
            self.token_weights = self.compute_weights_from_frequencies(
                token_frequencies,
                strategy=self.weight_strategy,
                beta=self.beta,
                smoothing=self.smoothing,
                normalize=True
            ).to(logits.device)

        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            # Create smoothed targets
            with torch.no_grad():
                smoothed_targets = torch.zeros_like(shift_logits)
                smoothed_targets.fill_(self.label_smoothing / (vocab_size - 1))
                valid_indices = (shift_labels != self.ignore_index)
                if valid_indices.any():
                    smoothed_targets[valid_indices, shift_labels[valid_indices]] = \
                        1.0 - self.label_smoothing

            # Compute loss with smoothed targets
            loss = -F.log_softmax(shift_logits, dim=-1) * smoothed_targets
            loss = loss.sum(dim=-1)
        else:
            # Standard cross-entropy without label smoothing
            loss = F.cross_entropy(
                shift_logits,
                shift_labels,
                reduction='none',
                ignore_index=self.ignore_index
            )

        # Apply token weights if available
        if self.token_weights is not None:
            # Create weight tensor for current batch
            batch_weights = torch.ones_like(loss)

            # Apply weights only to valid (non-ignored) tokens
            valid_mask = (shift_labels != self.ignore_index)
            if valid_mask.any():
                valid_labels = shift_labels[valid_mask]
                # Clamp labels to valid range (in case of any out-of-vocab tokens)
                valid_labels = torch.clamp(valid_labels, 0, len(self.token_weights) - 1)
                batch_weights[valid_mask] = self.token_weights[valid_labels]

            # Apply weights to loss
            loss = loss * batch_weights

        # Apply reduction
        if self.reduction == "mean":
            # For mean reduction with ignore_index, we need to compute
            # the mean only over non-ignored tokens
            valid_mask = (shift_labels != self.ignore_index)
            if valid_mask.any():
                loss = loss[valid_mask].mean()
            else:
                loss = loss.mean()  # Fallback if all tokens are ignored
        elif self.reduction == "sum":
            loss = loss.sum()
        # If reduction is 'none', return per-token loss

        return loss

    def update_weights(self, token_weights: torch.Tensor):
        """
        Update the token weights used for loss weighting.

        Args:
            token_weights: New token weights (shape: [vocab_size])
        """
        # Update the buffer's value
        with torch.no_grad():
            # Use assignment instead of copy_ to handle None -> Tensor case
            self.token_weights = token_weights