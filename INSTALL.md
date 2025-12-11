# Installation Guide

## Quick Install

```bash
pip install -r requirements.txt
```

## Detailed Installation

### 1. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify Installation

```bash
# Check device availability
python3 src/phase0_check_device.py

# Test imports
python3 -c "import torch, transformers, peft, datasets; print('✅ All packages installed!')"
```

## Platform-Specific Notes

### Apple Silicon (MPS)
- PyTorch will automatically use MPS if available
- No additional setup needed
- Note: `bitsandbytes` is not available for MPS

### CUDA (NVIDIA GPU)
- Install CUDA-enabled PyTorch if needed:
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  ```
- `bitsandbytes` can be installed for quantization:
  ```bash
  pip install bitsandbytes
  ```

### CPU Only
- All packages work on CPU
- Will be slower but functional
- No additional setup needed

## Required Packages

### Core Dependencies
- **torch**: PyTorch for deep learning
- **transformers**: HuggingFace Transformers for models
- **datasets**: HuggingFace Datasets for data loading
- **peft**: Parameter-Efficient Fine-Tuning (LoRA)
- **accelerate**: Training acceleration utilities

### Evaluation
- **evaluate**: HuggingFace evaluation metrics
- **scikit-learn**: Machine learning utilities (for probing)

### Visualization
- **matplotlib**: Plotting library
- **seaborn**: Statistical visualization
- **pandas**: Data manipulation

### Utilities
- **numpy**: Numerical computing
- **tqdm**: Progress bars
- **safetensors**: Safe model serialization
- **tokenizers**: Fast tokenization
- **huggingface-hub**: Model downloading

## Troubleshooting

### Import Errors
If you get import errors, make sure:
1. Virtual environment is activated
2. All packages are installed: `pip install -r requirements.txt`
3. Python version is 3.8+ (check with `python3 --version`)

### MPS Issues
If MPS (Apple Silicon) has issues:
- The scripts automatically fall back to CPU for generation
- Model loading and forward passes work fine on MPS

### CUDA Issues
If CUDA is not detected:
- Check CUDA installation: `nvidia-smi`
- Install CUDA-enabled PyTorch if needed
- Scripts will fall back to CPU

### Memory Issues
If you run out of memory:
- Reduce batch size in training scripts
- Use gradient accumulation
- Consider quantization (4-bit) for very large models

## Version Compatibility

Tested with:
- Python 3.8+
- PyTorch 2.0+
- Transformers 4.40+
- PEFT 0.8+

## Next Steps

After installation:
1. Run `python3 src/phase0_check_device.py` to verify setup
2. Run `python3 run_pipeline.py` to start the project

