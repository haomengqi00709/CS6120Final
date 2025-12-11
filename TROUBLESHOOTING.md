# Troubleshooting Guide

## Common Issues and Solutions

### 1. Transformers Import Error: "No module named 'transformers.modeling_layers'"

**Error:**
```
RuntimeError: Failed to import transformers.trainer because of the following error:
No module named 'transformers.modeling_layers'
```

**Solution:**
This is usually caused by an incomplete or corrupted transformers installation. Try:

```bash
# Reinstall transformers
pip uninstall transformers -y
pip install transformers>=4.40.0

# Or upgrade
pip install --upgrade transformers

# If that doesn't work, reinstall all dependencies
pip install --upgrade -r requirements.txt
```

**Alternative:** If you're using a virtual environment, try recreating it:
```bash
deactivate
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### 2. MPS (Apple Silicon) Tensor Size Error

**Error:**
```
failed assertion `[MPSTemporaryNDArray initWithDevice:descriptor:] Error: total bytes of NDArray > 2**32'
```

**Solution:**
This is handled automatically in the scripts. Generation operations will fall back to CPU. The scripts have been updated to handle this.

If you want to force CPU usage:
```python
# In load_base_model.py, change:
device = torch.device("cpu")
dtype = torch.float32
```

---

### 3. CUDA Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
- Reduce batch size in training scripts
- Increase gradient accumulation steps
- Use smaller max_length
- Enable gradient checkpointing

In `phase3_finetune_lora.py`, you can adjust:
```python
batch_size=2  # Reduce from 4
gradient_accumulation_steps=8  # Increase from 4
max_length=256  # Reduce from 512
```

---

### 4. ModuleNotFoundError

**Error:**
```
ModuleNotFoundError: No module named 'peft'
```

**Solution:**
Install missing packages:
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install peft transformers datasets
```

---

### 5. Dataset Loading Issues

**Error:**
```
ConnectionError: Failed to download dataset
```

**Solution:**
- Check internet connection
- Datasets are cached after first download
- If offline, ensure datasets are already cached in `~/.cache/huggingface/datasets/`

---

### 6. PEFT/LoRA Configuration Errors

**Error:**
```
ValueError: target_modules not found in model
```

**Solution:**
The model architecture might be different. Check the model's attention layer names:
```python
# In phase3_finetune_lora.py, you might need to adjust:
target_modules=[
    "q_proj",
    "k_proj", 
    "v_proj",
    "o_proj"
]
```

For Qwen models, these should be correct, but verify if needed.

---

### 7. Python Version Issues

**Error:**
```
SyntaxError or ImportError related to Python version
```

**Solution:**
Ensure Python 3.8+ is being used:
```bash
python3 --version  # Should be 3.8 or higher
```

If using an older version, upgrade Python or use a virtual environment with the correct version.

---

### 8. Import Errors in Pipeline

**Error:**
```
ImportError: cannot import name 'X' from 'phaseY_script'
```

**Solution:**
Make sure you're running from the project root:
```bash
cd /path/to/Project
python3 run_pipeline.py
```

Or use absolute imports in scripts.

---

### 9. File Not Found Errors

**Error:**
```
FileNotFoundError: data/custom_dataset.jsonl
```

**Solution:**
Ensure you've run Phase 1 first:
```bash
python3 src/phase1_convert_profile_to_dataset.py
```

Or check that the file exists:
```bash
ls -la data/custom_dataset.jsonl
```

---

### 10. Permission Errors

**Error:**
```
PermissionError: [Errno 13] Permission denied
```

**Solution:**
Check file permissions:
```bash
chmod +x src/*.py
chmod +x run_pipeline.py
```

Or run with appropriate permissions.

---

## Getting Help

If you encounter other issues:

1. **Check versions:**
   ```bash
   python3 -c "import torch, transformers, peft; print(f'PyTorch: {torch.__version__}, Transformers: {transformers.__version__}, PEFT: {peft.__version__}')"
   ```

2. **Verify installation:**
   ```bash
   pip list | grep -E "(torch|transformers|peft|datasets)"
   ```

3. **Check logs:**
   - Look at the full error traceback
   - Check `outputs/pipeline_results.json` for execution logs

4. **Reinstall dependencies:**
   ```bash
   pip install --upgrade --force-reinstall -r requirements.txt
   ```

---

## Version Compatibility Matrix

| Package | Minimum | Maximum | Tested |
|---------|---------|---------|--------|
| Python | 3.8 | 3.13 | 3.13 |
| PyTorch | 2.0.0 | <2.7.0 | 2.6.0 |
| Transformers | 4.40.0 | <5.0.0 | 4.48.3 |
| PEFT | 0.8.0 | Latest | 0.8.0+ |
| Datasets | 2.14.0 | Latest | 2.14.0+ |

---

## Quick Fixes

**Most common fix:**
```bash
pip install --upgrade transformers torch peft
```

**Nuclear option (recreate environment):**
```bash
deactivate
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

