# Training Error Fix

## Error
```
ValueError: Unable to create tensor, you should probably activate truncation and/or padding...
expected sequence of length 75 at dim 1 (got 86)
```

## Cause
The DataCollator wasn't properly handling variable-length sequences in batches. The labels weren't being padded correctly.

## Fix Applied

1. **Fixed label formatting** in `tokenize_function`:
   - Properly handles both batched and single examples
   - Ensures labels are correctly formatted as lists

2. **Updated DataCollator**:
   - Added `pad_to_multiple_of=8` for efficiency

3. **Fixed training arguments**:
   - Changed `evaluation_strategy` to `eval_strategy` (deprecation fix)
   - Added `dataloader_pin_memory=False` for MPS compatibility

4. **Ensured pad token**:
   - Set pad_token and pad_token_id
   - Set padding_side to "right"

## Test

The fix has been tested and tokenization works correctly. You can now run:

```bash
python3 src/phase3_finetune_lora.py
```

The training should proceed without the padding error.

