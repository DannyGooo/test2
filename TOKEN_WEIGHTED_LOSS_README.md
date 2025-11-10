# Token-Weighted Cross-Entropy Loss

## Overview

Token-Weighted Cross-Entropy Loss is a custom loss function designed to address the issue of frequent tokens (like HTML tags `<div>`, `<span>`, `</div>`) dominating gradients during training. This implementation assigns inverse weights based on token frequency, reducing the gradient contribution from overly frequent tokens that can cause format loops in generated outputs.

## Problem Statement

When training on HTML or code data, certain tokens appear very frequently and dominate the gradient updates. This causes the model to become overconfident in repeating these tokens, leading to:
- Format loops where the model gets stuck repeating patterns
- Poor diversity in generated outputs
- Difficulty learning meaningful content beyond structural tokens

## Solution

Token-Weighted CE applies weights inversely proportional to token frequency, effectively:
- Reducing gradient contribution from frequent tokens
- Balancing learning across all vocabulary tokens
- Preventing the model from over-fitting to structural patterns

## Usage

### Basic Usage

Enable token-weighted loss by adding these flags to your training script:

```bash
--use_token_weighted_loss True \
--token_weight_strategy "inverse_frequency" \
--token_weight_cache "output/token_frequencies_cache.json"
```

### Full Example

```bash
deepspeed src/train/train_sft.py \
    --model_id "Qwen/Qwen2.5-VL-3B-Instruct" \
    --data_path "/path/to/your/data.json" \
    --use_token_weighted_loss True \
    --token_weight_strategy "inverse_frequency" \
    --token_weight_beta 0.9999 \
    --token_weight_smoothing 1.0 \
    --token_weight_cache "output/token_frequencies_cache.json" \
    --compute_token_frequencies True \
    # ... other training arguments
```

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--use_token_weighted_loss` | `False` | Enable token-weighted cross-entropy loss |
| `--token_weight_strategy` | `"inverse_frequency"` | Weighting strategy: `"inverse_frequency"`, `"logarithmic"`, or `"class_balanced"` |
| `--token_weight_beta` | `0.9999` | Beta parameter for class-balanced strategy |
| `--token_weight_smoothing` | `1.0` | Smoothing factor to prevent division by zero |
| `--token_weight_cache` | `None` | Path to cache computed token frequencies |
| `--compute_token_frequencies` | `True` | Whether to compute frequencies from training data |

## Weighting Strategies

### 1. Inverse Frequency (Recommended for HTML/Code)
```python
weight = 1.0 / sqrt(frequency + smoothing)
```
- Provides strong suppression of frequent tokens
- Good balance between suppression and maintaining gradient flow
- Best for addressing format loops in structured data

### 2. Logarithmic
```python
weight = 1.0 / log(1 + frequency + smoothing)
```
- Gentler suppression of frequent tokens
- Better for maintaining some influence from frequent tokens
- Suitable when you don't want to completely suppress common patterns

### 3. Class Balanced
```python
effective_num = 1.0 - beta^frequency
weight = (1.0 - beta) / effective_num
```
- Inspired by focal loss
- Most aggressive suppression
- Useful for extreme imbalance scenarios

## How It Works

1. **Token Frequency Computation**:
   - Analyzes training dataset to count token occurrences
   - Excludes padding tokens (IGNORE_INDEX = -100)
   - Can sample up to 10,000 examples for large datasets

2. **Weight Calculation**:
   - Computes weights based on chosen strategy
   - Normalizes weights to maintain loss scale (mean = 1.0)
   - Caches results for reuse across runs

3. **Loss Application**:
   - Overrides trainer's `compute_loss` method
   - Applies per-token weights during loss computation
   - Maintains compatibility with label smoothing and other features

## Performance Considerations

- **Memory**: Token weights are stored as a buffer (vocab_size × 4 bytes)
- **Computation**: Minimal overhead - just element-wise multiplication during loss
- **Caching**: First run computes frequencies; subsequent runs load from cache
- **Sampling**: For large datasets, frequencies are computed from a 10k sample

## Monitoring Results

During training, the system will log:
- Top 20 most frequent tokens and their weights
- Token frequency statistics
- Loss values showing the effect of weighting

Example output:
```
Computing token frequencies for token-weighted loss...
Analyzing 8000 training samples...
Top 20 most frequent tokens:
  1. Token '</div>' (id=2134): 5432 occurrences
  2. Token '<div>' (id=2133): 5201 occurrences
  3. Token '<span>' (id=3421): 4832 occurrences
  ...
Token-weighted loss configured successfully
```

## Compatibility

- Works with LoRA fine-tuning
- Compatible with DeepSpeed ZeRO-3
- Supports gradient checkpointing
- Works alongside label smoothing
- Compatible with mixed precision training (bf16/fp16)

## Troubleshooting

### Issue: Format loops still occurring
- Try `"class_balanced"` strategy for more aggressive suppression
- Decrease `token_weight_smoothing` to 0.1
- Increase `token_weight_beta` to 0.99999

### Issue: Model not learning structural patterns
- Switch to `"logarithmic"` strategy for gentler suppression
- Increase `token_weight_smoothing` to 10.0
- Consider training in two phases: first without weighting, then with

### Issue: Out of memory when computing frequencies
- The system automatically samples 10k examples max
- Use `--token_weight_cache` to avoid recomputation
- Reduce sample size by modifying `max_samples` in train_sft.py

## Implementation Details

The implementation consists of:
1. `src/loss/token_weighted_loss.py` - Core loss implementation
2. `src/loss/loss_factory.py` - Factory integration
3. `src/trainer/sft_trainer.py` - Trainer override for custom loss
4. `src/train/train_sft.py` - Frequency computation and integration
5. `src/params.py` - Configuration parameters

## Testing

Run the test suite to verify installation:
```bash
conda activate qwen3vl-flash-attn
python test_token_weighted_loss.py
```

## Citation

If you find this implementation helpful, please consider citing:
```
Token-Weighted Cross-Entropy Loss for Qwen3-VL
Implementation for addressing format loops in HTML/code generation
```