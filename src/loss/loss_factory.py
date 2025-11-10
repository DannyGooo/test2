from .class_balance_loss import ClassBalancedCrossEntropyLoss, ClassBalancedFocalLoss
from .focal_loss import FocalLossCE
from .token_weighted_loss import TokenWeightedCrossEntropyLoss
import torch.nn as nn
import torch

def get_loss_function(training_args, samples_per_class=None, token_frequencies=None, vocab_size=None):
    
    if training_args.loss_type == "cross_entropy":
        return nn.CrossEntropyLoss()
    
    elif training_args.loss_type == "focal_loss":
        alpha = None if training_args.focal_alpha is None else [float(a) for a in training_args.focal_alpha.split(",")]
        return FocalLossCE(alpha=alpha, gamma=training_args.focal_gamma, reduction="mean")
    
    elif training_args.loss_type == "class_balanced_cross_entropy":
        return ClassBalancedCrossEntropyLoss(samples_per_cls=samples_per_class, beta=training_args.class_balanced_beta, reduction="mean")
    
    elif training_args.loss_type == "class_balanced_focal_loss":
        return ClassBalancedFocalLoss(samples_per_cls=samples_per_class, beta=training_args.class_balanced_beta, gamma=training_args.focal_gamma, reduction="mean")

    elif training_args.loss_type == "token_weighted_ce":
        # Compute token weights if frequencies are provided
        token_weights = None
        if token_frequencies is not None:
            token_weights = TokenWeightedCrossEntropyLoss.compute_weights_from_frequencies(
                torch.tensor(token_frequencies, dtype=torch.float32),
                strategy=getattr(training_args, 'token_weight_strategy', 'inverse_frequency'),
                beta=getattr(training_args, 'token_weight_beta', 0.9999),
                smoothing=getattr(training_args, 'token_weight_smoothing', 1.0),
                normalize=True
            )

        return TokenWeightedCrossEntropyLoss(
            token_weights=token_weights,
            weight_strategy=getattr(training_args, 'token_weight_strategy', 'inverse_frequency'),
            beta=getattr(training_args, 'token_weight_beta', 0.9999),
            smoothing=getattr(training_args, 'token_weight_smoothing', 1.0),
            label_smoothing=getattr(training_args, 'label_smoothing_factor', 0.0),
            vocab_size=vocab_size
        )

    else:
        raise ValueError(f"Unknown loss type: {training_args.loss_type}")