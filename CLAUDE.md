# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a CS6120 NLP project that explores how LoRA (Low-Rank Adaptation) fine-tuning affects both external performance and internal representations of a small language model (Qwen2.5-0.5B-Instruct). The project compares pre- and post-finetuning behavior using standard benchmarks (SST-2, WikiText-2) and probing analysis on hidden states.

## Environment Setup

### Virtual Environment
The project uses a Python virtual environment in `myenv/`:
```bash
# Activate the environment
source myenv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Critical Version Compatibility
The project requires specific versions for compatibility:
- `transformers==4.46.3` (compatible with PEFT 0.10.0)
- `peft==0.10.0` (compatible with transformers 4.46.3)
- `torch>=2.0.0,<2.7.0`

If you encounter `"No module named 'transformers.modeling_layers'"` errors:
```bash
pip install --upgrade peft
python3 -c "from transformers import Trainer; from peft import LoraConfig; print('OK')"
```

### Device Detection
The project auto-detects available hardware (CUDA/MPS/CPU):
```bash
# Check device availability
python3 src/phase0_check_device.py
```

## Running the Pipeline

### Complete Pipeline
The main orchestrator runs all phases sequentially:
```bash
# Run all phases from scratch
python3 run_pipeline.py

# Skip specific phases (0-5)
python3 run_pipeline.py --skip 0 1

# Quiet mode (reduced output)
python3 run_pipeline.py --quiet
```

### Pipeline Phases
| Phase | Name | Script | Can Skip? |
|-------|------|--------|-----------|
| 0 | Setup & Environment | `phase0_check_device.py` | Yes |
| 1 | Dataset Creation | `phase1_convert_profile_to_dataset.py` | Yes (if dataset exists) |
| 2 | Baseline Evaluation | `phase2_run_baseline_eval.py` | No (critical) |
| 3 | LoRA Fine-tuning | `phase3_finetune_lora.py` | Yes |
| 4 | Post-Finetuning Eval | `phase4_run_post_eval.py` | Yes |
| 5 | Visualization | `phase5_viz.py` | Yes |

### Individual Phase Commands
```bash
# Phase 1: Create custom dataset
python3 src/phase1_convert_profile_to_dataset.py

# Phase 2: Run baseline evaluation
python3 src/phase2_run_baseline_eval.py

# Phase 3: LoRA fine-tuning
python3 src/phase3_finetune_lora.py

# Phase 4: Post-LoRA evaluation
python3 src/phase4_run_post_eval.py

# Phase 5: Create visualizations
python3 src/phase5_viz.py
```

## Architecture

### Phase Organization
The codebase is organized by pipeline phases, with scripts prefixed by phase number:
- **Phase 0** (`phase0_*.py`): Setup and device detection
- **Phase 1** (`phase1_*.py`): Dataset creation and validation
- **Phase 2** (`phase2_*.py`): Baseline evaluation (SST-2, WikiText-2, probing)
- **Phase 3** (`phase3_*.py`): LoRA fine-tuning
- **Phase 4** (`phase4_*.py`): Post-LoRA evaluation
- **Phase 5** (`phase5_*.py`): Visualization and comparison

### Data Flow
```
data/Jason_Profile_70.json (70 facts)
    ↓ [Phase 1: Convert]
data/custom_dataset.jsonl (213 instruction-response pairs)
    ↓ [Phase 3: LoRA Training]
outputs/lora_adapter/ (LoRA weights)
    ↓ [Phase 4: Evaluation]
outputs/eval_lora/ (Post-training results)
    ↓ [Phase 5: Visualization]
outputs/probing/layer_curve.png, metric_comparison.png
```

### Custom Dataset Format
The dataset uses JSONL format with instruction-response pairs:
```json
{"instruction": "Who is Jason Hao?", "response": "Jason Hao is..."}
```
- Source: `data/Jason_Profile_70.json` (70 facts)
- Output: `data/custom_dataset.jsonl` (213 training examples)
- Split: 80/20 train/val (170 train, 43 validation)

### LoRA Configuration
Fine-tuning uses PEFT with the following config:
- Rank: r=8
- Alpha: 16
- Dropout: 0.05
- Target modules: q_proj, v_proj, k_proj, o_proj (attention layers)
- Training: 3 epochs, learning rate 3e-4, batch size 4, gradient accumulation 4

### Evaluation Metrics
The project measures:
1. **SST-2 Sentiment**: Accuracy on sentiment classification
2. **WikiText-2**: Perplexity (lower is better) using sliding window
3. **Probing Analysis**: Layer-wise hidden state classification using logistic regression with 5-fold cross-validation

### Probing Methodology
Hidden state extraction and probing:
1. Extract hidden states from all model layers using `output_hidden_states=True`
2. Apply mean pooling over sequence length for each layer
3. Train logistic regression probe per layer on SST-2 sentiment
4. Evaluate using 5-fold cross-validation
5. Compare probe accuracy across layers before/after LoRA

## Device-Specific Considerations

### Apple Silicon (MPS) Handling
The codebase includes special handling for MPS limitations:
- `src/mps_helper.py` contains utilities for MPS-safe operations
- MPS has tensor size limits (max 2^32 bytes) that can cause issues
- Generation operations include automatic CPU fallback for MPS failures
- Device auto-detection prioritizes: CUDA → MPS → CPU

### dtype Selection
- CUDA/MPS: Uses `torch.float16` for efficiency
- CPU: Uses `torch.float32` for compatibility

## Output Structure
```
outputs/
├── lora_adapter/              # LoRA adapter weights (Phase 3)
│   ├── adapter_model.bin
│   ├── adapter_config.json
│   └── training_info.json
├── eval_baseline/             # Pre-LoRA results (Phase 2)
│   ├── sst2_results.json
│   ├── wikitext2_ppl.json
│   └── probing_results.json
├── eval_lora/                 # Post-LoRA results (Phase 4)
│   ├── sst2_results.json
│   ├── wikitext2_ppl.json
│   └── probing_results.json
├── probing/                   # Visualizations (Phase 5)
│   ├── layer_curve.png        # Probe accuracy by layer comparison
│   └── metric_comparison.png  # SST-2 and perplexity comparison
├── comparison_table.csv       # Summary metrics table
└── pipeline_results.json      # Pipeline execution log
```

## Smart Skipping
The pipeline automatically avoids redundant work:
- **Phase 1**: Validates existing dataset instead of recreating
- **Phase 2**: Loads baseline results from files if they exist
- **Phase 3**: Skips training if LoRA adapter already exists
- **Phase 4**: Loads post-eval results if they exist

## Key Implementation Details

### Chat Template Usage
The fine-tuning script (`phase3_finetune_lora.py`) formats data using the model's chat template:
```python
messages = [
    {"role": "user", "content": instruction},
    {"role": "assistant", "content": response}
]
text = tokenizer.apply_chat_template(messages, tokenize=False,
                                     add_generation_prompt=False,
                                     enable_thinking=False)
```

### DataCollator
The project uses `DataCollatorForLanguageModeling` which automatically creates labels from input_ids for causal language modeling. Do not manually set labels during tokenization.

### Error Handling
- **Critical phases (0, 1, 2)**: Pipeline stops on failure
- **Non-critical phases (3, 4, 5)**: Pipeline continues on failure
- All errors logged in `outputs/pipeline_results.json`

## Model Information
- **Base Model**: Qwen/Qwen2.5-0.5B-Instruct
- **Size**: 0.5B parameters (small, suitable for local development)
- **Hardware Requirements**: 8-12GB GPU recommended (CPU fallback available)
- **Quantization**: Optional 4-bit quantization via bitsandbytes (CUDA only)
