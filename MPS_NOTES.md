# MPS (Apple Silicon) Compatibility Notes

## Issue
MPS (Metal Performance Shaders) on Apple Silicon has a limitation where tensor sizes cannot exceed 2^32 bytes (~4GB). This can cause errors during model generation, especially with larger context windows or longer sequences.

## Error Message
```
failed assertion `[MPSTemporaryNDArray initWithDevice:descriptor:] Error: total bytes of NDArray > 2**32'
```

## Solutions Implemented

### 1. Automatic CPU Fallback
The scripts now automatically fall back to CPU for generation operations when MPS fails. This ensures compatibility but may be slower.

### 2. Reduced Generation Tokens
For MPS devices, we reduce `max_new_tokens` to avoid hitting the limit:
- SST-2 classification: 5 tokens (enough for "positive" or "negative")
- Model test: 10 tokens

### 3. Device-Specific Handling
The evaluation scripts detect MPS and handle it appropriately:
- Model loading: Works fine on MPS
- Generation: Falls back to CPU if needed
- Forward passes: Usually work fine on MPS

## Recommendations

### Option 1: Use CPU for Generation (Recommended for Stability)
You can modify the device detection to prefer CPU for generation-heavy tasks:

```python
# In load_base_model.py, change:
if torch.backends.mps.is_available():
    device = torch.device("cpu")  # Use CPU instead of MPS for stability
```

### Option 2: Use Smaller Batch Sizes
If you want to stick with MPS, use smaller batch sizes and shorter sequences.

### Option 3: Use CUDA (if available)
CUDA doesn't have this limitation and is generally faster.

## Performance Notes

- **Model Loading**: Works fine on MPS
- **Forward Passes**: Generally faster on MPS than CPU
- **Generation**: May need CPU fallback due to tensor size limits
- **Training**: Should work on MPS, but may need smaller batch sizes

## For Your Project

The scripts are now updated to handle MPS gracefully:
1. Model loads on MPS ✅
2. Generation falls back to CPU if needed ✅
3. Evaluation should work with automatic fallback ✅

If you encounter issues, you can force CPU usage by modifying `load_base_model.py`:
```python
# Force CPU
device = torch.device("cpu")
dtype = torch.float32
```

## Status
✅ Scripts updated to handle MPS limitations
✅ Automatic CPU fallback implemented
✅ Reduced token generation for MPS compatibility


