# Phase File Numbering System

## Phase 0: Setup & Environment
- `phase0_check_device.py` - Device verification
- `phase0_setup_directories.py` - Create directory structure (in root)

## Phase 1: Create Custom Dataset
- `phase1_convert_profile_to_dataset.py` - Convert JSON profile to training dataset
- `phase1_validate_dataset.py` - Validate dataset format

## Phase 2: Baseline Evaluation (Pre-LoRA)
- `phase2_prepare_sst2.py` - Prepare SST-2 dataset
- `phase2_prepare_wikitext2.py` - Prepare WikiText-2 dataset
- `phase2_prepare_all_datasets.py` - Prepare all datasets
- `phase2_load_base_model.py` - Load base model
- `phase2_eval_sst2.py` - SST-2 sentiment evaluation
- `phase2_eval_ppl.py` - WikiText-2 perplexity evaluation
- `phase2_probing.py` - Probing analysis
- `phase2_run_baseline_eval.py` - Run all baseline evaluations

## Phase 3: LoRA Fine-tuning
- `phase3_finetune_lora.py` - LoRA fine-tuning script

## Phase 4: Post-Finetuning Evaluation
- `phase4_eval_sst2.py` - SST-2 evaluation with LoRA
- `phase4_eval_ppl.py` - WikiText-2 evaluation with LoRA
- `phase4_probing.py` - Probing analysis with LoRA
- `phase4_run_post_eval.py` - Run all post-LoRA evaluations

## Phase 5: Visualization & Analysis
- `phase5_viz.py` - Create visualizations and comparison plots

## Helper/Utility Files
- `mps_helper.py` - MPS compatibility helpers (no phase number - utility)

