# Pipeline Script Guide

The `run_pipeline.py` script orchestrates all phases of the CS6120 project in sequence.

## 🚀 Quick Start

### Run All Phases
```bash
python3 run_pipeline.py
```

### Skip Specific Phases
```bash
# Skip setup and dataset creation (if already done)
python3 run_pipeline.py --skip 0 1

# Run only baseline evaluation
python3 run_pipeline.py --skip 0 1 3 4 5

# Run from Phase 3 onwards
python3 run_pipeline.py --skip 0 1 2
```

### Quiet Mode
```bash
python3 run_pipeline.py --quiet
```

## 📋 Phase Overview

| Phase | Name | Description | Can Skip? |
|-------|------|-------------|-----------|
| 0 | Setup & Environment | Check device availability | ✅ Yes |
| 1 | Create Custom Dataset | Convert profile to dataset | ✅ Yes |
| 2 | Baseline Evaluation | Run pre-LoRA evaluations | ❌ No (critical) |
| 3 | LoRA Fine-tuning | Fine-tune model with LoRA | ✅ Yes |
| 4 | Post-Finetuning Evaluation | Re-run evaluations with LoRA | ✅ Yes |
| 5 | Visualization & Analysis | Create comparison plots | ✅ Yes |

## 🔄 Pipeline Flow

```
Phase 0: Setup
    ↓
Phase 1: Dataset Creation
    ↓
Phase 2: Baseline Evaluation
    ↓
Phase 3: LoRA Fine-tuning
    ↓
Phase 4: Post-Finetuning Evaluation
    ↓
Phase 5: Visualization
```

## 📊 What Gets Run

### Phase 0: Setup & Environment
- Checks device availability (CUDA/MPS/CPU)
- Verifies environment setup

### Phase 1: Create Custom Dataset
- Converts `data/Jason_Profile_70.json` to `data/custom_dataset.jsonl`
- Validates dataset format
- **Note**: Skips if dataset already exists

### Phase 2: Baseline Evaluation
- Loads base model
- Runs SST-2 sentiment evaluation
- Runs WikiText-2 perplexity evaluation
- Runs probing analysis
- **Note**: Skips if results already exist (loads from files)

### Phase 3: LoRA Fine-tuning
- Prepares training data
- Configures LoRA adapters
- Fine-tunes model
- Saves adapter to `outputs/lora_adapter/`
- **Note**: Skips if adapter already exists

### Phase 4: Post-Finetuning Evaluation
- Loads LoRA adapter
- Re-runs all evaluations (SST-2, WikiText-2, probing)
- Compares with baseline
- **Note**: Skips if no LoRA adapter found

### Phase 5: Visualization
- Creates comparison plots
- Generates analysis visualizations
- Saves to `outputs/probing/`

## 📁 Output Files

The pipeline saves results to:
- `outputs/pipeline_results.json` - Complete pipeline execution log
- `outputs/eval_baseline/` - Baseline evaluation results
- `outputs/eval_lora/` - Post-LoRA evaluation results
- `outputs/lora_adapter/` - Trained LoRA adapter weights
- `outputs/probing/` - Visualization plots

## ⚙️ Options

### `--skip PHASE [PHASE ...]`
Skip specific phases (0-5). Useful when:
- You've already run some phases
- You want to test specific phases
- You're debugging

### `--quiet`
Reduce output verbosity. Only shows errors and final summary.

## 🔍 Smart Skipping

The pipeline automatically skips phases if:
- **Phase 1**: Dataset already exists → validates instead of recreating
- **Phase 2**: Baseline results exist → loads from files
- **Phase 3**: LoRA adapter exists → skips training
- **Phase 4**: Post-eval results exist → loads from files

## 📝 Examples

### First Time Run
```bash
# Run everything from scratch
python3 run_pipeline.py
```

### Re-run Only Evaluation
```bash
# Skip setup, dataset, and fine-tuning
python3 run_pipeline.py --skip 0 1 3
```

### Test Only Fine-tuning
```bash
# Skip everything except fine-tuning
python3 run_pipeline.py --skip 0 1 2 4 5
```

### Resume After Fine-tuning
```bash
# Run post-evaluation and visualization
python3 run_pipeline.py --skip 0 1 2 3
```

## ⚠️ Error Handling

- **Critical phases (0, 1, 2)**: Pipeline stops if they fail
- **Non-critical phases (3, 4, 5)**: Pipeline continues if they fail
- All errors are logged in `outputs/pipeline_results.json`

## 🎯 Exit Codes

- `0`: Success
- `1`: Critical phase failed
- `130`: Interrupted by user (Ctrl+C)

## 📊 Pipeline Results

After running, check `outputs/pipeline_results.json` for:
- Execution time
- Phase status (success/failed/skipped)
- Results from each phase
- Error messages (if any)

