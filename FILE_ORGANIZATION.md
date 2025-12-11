# File Organization by Phase

All scripts are now numbered according to their phase for easy identification.

## 📁 Directory Structure

```
Project/
├── src/
│   ├── phase0_check_device.py          # Phase 0: Device verification
│   ├── phase1_convert_profile_to_dataset.py  # Phase 1: Convert profile to dataset
│   ├── phase1_validate_dataset.py      # Phase 1: Validate dataset
│   ├── phase2_prepare_sst2.py          # Phase 2: Prepare SST-2 dataset
│   ├── phase2_prepare_wikitext2.py     # Phase 2: Prepare WikiText-2 dataset
│   ├── phase2_prepare_all_datasets.py  # Phase 2: Prepare all datasets
│   ├── phase2_load_base_model.py       # Phase 2: Load base model
│   ├── phase2_eval_sst2.py             # Phase 2: SST-2 evaluation
│   ├── phase2_eval_ppl.py             # Phase 2: WikiText-2 perplexity
│   ├── phase2_probing.py              # Phase 2: Probing analysis
│   ├── phase2_run_baseline_eval.py    # Phase 2: Run all baseline evals
│   ├── mps_helper.py                  # Utility: MPS compatibility
│   └── __init__.py
├── phase0_setup_directories.py         # Phase 0: Setup directories
└── rename_files.py                     # Utility: File renaming script
```

## 🔢 Phase Numbering System

### Phase 0: Setup & Environment
- `phase0_check_device.py` - Check available devices (CUDA/MPS/CPU)
- `phase0_setup_directories.py` - Create project directory structure

### Phase 1: Create Custom Dataset
- `phase1_convert_profile_to_dataset.py` - Convert JSON profile to JSONL dataset
- `phase1_validate_dataset.py` - Validate dataset format and structure

### Phase 2: Baseline Evaluation (Pre-LoRA)
- `phase2_prepare_sst2.py` - Download and prepare SST-2 dataset
- `phase2_prepare_wikitext2.py` - Download and prepare WikiText-2 dataset
- `phase2_prepare_all_datasets.py` - Prepare all evaluation datasets
- `phase2_load_base_model.py` - Load base pretrained model
- `phase2_eval_sst2.py` - Evaluate sentiment classification on SST-2
- `phase2_eval_ppl.py` - Evaluate perplexity on WikiText-2
- `phase2_probing.py` - Perform probing analysis on hidden states
- `phase2_run_baseline_eval.py` - Run all baseline evaluations

### Phase 3: LoRA Fine-tuning (To be created)
- `phase3_finetune_lora.py` - Fine-tune model with LoRA adapters

### Phase 4: Post-Finetuning Evaluation (To be created)
- `phase4_eval_sst2.py` - Re-evaluate SST-2 with LoRA model
- `phase4_eval_ppl.py` - Re-evaluate WikiText-2 with LoRA model
- `phase4_probing.py` - Re-run probing with LoRA model
- `phase4_run_post_eval.py` - Run all post-LoRA evaluations

### Phase 5: Visualization & Analysis (To be created)
- `phase5_viz.py` - Create comparison plots and visualizations

## 🚀 Usage

### Running Individual Scripts
```bash
# Phase 0
python3 src/phase0_check_device.py
python3 phase0_setup_directories.py

# Phase 1
python3 src/phase1_convert_profile_to_dataset.py
python3 src/phase1_validate_dataset.py

# Phase 2
python3 src/phase2_prepare_all_datasets.py
python3 src/phase2_load_base_model.py
python3 src/phase2_run_baseline_eval.py  # Run all Phase 2 evaluations
```

### Importing in Other Scripts
```python
# Example: Importing Phase 2 modules
from phase2_load_base_model import load_base_model
from phase2_eval_sst2 import evaluate_sst2
from phase2_eval_ppl import evaluate_wikitext2
from phase2_probing import probing_analysis
```

## 📝 Notes

- All imports have been updated to use the new phase-numbered filenames
- Utility files like `mps_helper.py` don't have phase numbers (they're shared across phases)
- The `__init__.py` file allows importing from the `src` package

