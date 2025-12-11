# Phase 0: Setup & Environment - Instructions

## ✅ Completed Tasks

1. ✅ Created project directory structure
2. ✅ Created `requirements.txt` with all dependencies
3. ✅ Created device verification script (`src/check_device.py`)
4. ✅ Created README files for data and outputs directories

## 📝 Next Steps

### 1. Create all subdirectories
Run the setup script to create all necessary output directories:
```bash
python3 phase0_setup_directories.py
```

### 2. Install Dependencies
Install all required packages:
```bash
pip install -r requirements.txt
```

Or if you prefer a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Verify Device Availability
After installing PyTorch, check your available compute devices:
```bash
python3 src/phase0_check_device.py
```

This will tell you:
- Whether you have CUDA (NVIDIA GPU), MPS (Apple Silicon), or CPU
- Recommended settings for your hardware
- Whether you need quantization for memory efficiency

### 4. Verify Installation
Quick test to ensure everything is installed:
```bash
python3 -c "import torch, transformers, peft, datasets; print('✅ All core packages installed!')"
```

## 📂 Project Structure Created

```
Project/
├── data/                    # Datasets directory
│   └── README.md
├── src/                     # Source code
│   ├── __init__.py
│   └── check_device.py
├── outputs/                 # All outputs
│   ├── README.md
│   ├── lora_adapter/        # (to be created)
│   ├── eval_baseline/       # (to be created)
│   ├── eval_lora/           # (to be created)
│   └── probing/             # (to be created)
├── requirements.txt
├── phase0_setup_directories.py
└── plan.md
```

## ✨ Phase 0 Complete When:
- [x] Directory structure created
- [ ] All packages installed
- [ ] Device check script runs successfully
- [ ] You know which device you'll be using (CUDA/MPS/CPU)

Once these are done, proceed to **Phase 1: Create Custom Dataset**!


