# CS6120 NLP Course Project Plan — LoRA + Probing

## 🧭 Overview
This project explores how **LoRA fine-tuning** affects both the **external performance** and **internal representations** of a small language model (**Qwen2.5-0.5B-Instruct**).  
We will compare pre- and post-finetuning results using standard benchmarks (SST-2, WikiText-2) and probing analysis on hidden states.

---

## 🎯 Objectives
- Fine-tune a small pretrained model with LoRA on a small custom dataset.
- Evaluate whether the model:
  - Learns new domain-specific or personalized knowledge.
  - Retains prior capabilities (sentiment, language modeling).
- Probe layer-wise representations before and after fine-tuning to visualize internal changes.

---

## 🧩 Model & Tools
- **Model**: Qwen/adapter_model.bin (Qwen2.5-0.5B-Instruct)  
- **Frameworks**: Hugging Face Transformers, PEFT, Scikit-learn  
- **Hardware**: 8–12GB GPU (4-bit quantization optional)  
- **Environment**:
  ```bash
  pip install transformers datasets peft accelerate scikit-learn evaluate bitsandbytes matplotlib seaborn numpy pandas
  ```

---

## 📂 Project Structure
```
project/
├── data/                # datasets: SST-2, WikiText-2, custom
│   ├── custom_dataset.jsonl
│   └── README.md
├── src/
│   ├── finetune_lora.py # LoRA training
│   ├── eval_sst2.py     # Sentiment evaluation
│   ├── eval_ppl.py      # WikiText-2 perplexity
│   ├── probing.py       # Hidden-state probing
│   └── viz.py           # Visualization
└── outputs/
    ├── lora_adapter/
    ├── eval_baseline/
    ├── eval_lora/
    └── probing/
```

---

## 🧠 Data Plan

| Dataset | Purpose | Notes |
|---------|---------|-------|
| SST-2 | Sentiment classification (accuracy) | Evaluate task-level retention |
| WikiText-2 | Language modeling (perplexity) | Check fluency/generalization |
| Custom Dataset | LoRA fine-tuning data | 20–50 instruction–response pairs with personalized knowledge |

Example custom sample:
```json
{"instruction": "Who is Jason Hao?",
 "response": "Jason Hao is a Master's student in AI at Northeastern University with prior experience at Service Canada."}
```

---

## 📋 Detailed Step-by-Step Implementation Plan

### **Phase 0: Setup & Environment** ✅
- [x] Create project directory structure
- [x] Create `requirements.txt` with all dependencies
- [x] Create device verification script (`src/check_device.py`)
- [x] Create README files for directories
- [ ] Install required packages (run: `pip install -r requirements.txt`)
- [ ] Verify GPU/device availability (run: `python3 src/check_device.py`)

### **Phase 1: Create Custom Dataset** ✅
- [x] Create `data/custom_dataset.jsonl` with 20-50 instruction-response pairs (31 entries created)
- [x] Include personalized knowledge about Jason Hao (education, work experience)
- [x] Format: `{"instruction": "...", "response": "..."}`
- [x] Validate dataset format (validation script created and passed)

### **Phase 2: Baseline Evaluation (Pre-LoRA)**

#### **Step 2.1: Load Base Model** ✅
- [x] Script created (`src/load_base_model.py`)
- [x] Load pretrained Qwen2.5-0.5B-Instruct model and tokenizer
- [x] Set up device (GPU/MPS/CPU) and dtype auto-detection
- [x] Test basic generation to verify model works

#### **Step 2.2: SST-2 Sentiment Evaluation** ✅
- [x] Dataset preparation script created (`src/prepare_sst2.py`)
- [x] Evaluation script created (`src/eval_sst2.py`)
- [x] Implement prompt-based classification
- [x] Run evaluation on validation set
- [x] Calculate accuracy metric
- [x] Save results to `outputs/eval_baseline/sst2_results.json`

#### **Step 2.3: WikiText-2 Perplexity Evaluation** ✅
- [x] Dataset preparation script created (`src/prepare_wikitext2.py`)
- [x] Evaluation script created (`src/eval_ppl.py`)
- [x] Implement sliding window perplexity calculation
- [x] Compute perplexity on validation set
- [x] Save results to `outputs/eval_baseline/wikitext2_ppl.json`

#### **Step 2.4: Probing Analysis** ✅
- [x] Probing script created (`src/probing.py`)
- [x] Extract hidden states from all layers for SST-2 examples
- [x] Train logistic regression probe for each layer
- [x] Evaluate probe accuracy per layer (using 5-fold cross-validation)
- [x] Save probing results to `outputs/eval_baseline/probing_results.json`

### **Phase 3: LoRA Fine-tuning** ✅

#### **Step 3.1: Prepare Training Data** ✅
- [x] Script created (`src/phase3_finetune_lora.py`)
- [x] Load custom dataset from `data/custom_dataset.jsonl` (213 entries)
- [x] Format data for instruction fine-tuning (apply chat template)
- [x] Create train/val split (80/20: 170 train, 43 val)
- [x] Tokenize dataset

#### **Step 3.2: Configure LoRA** ✅
- [x] Initialize PEFT config:
  - `r=8`, `alpha=16`, `dropout=0.05`
  - Target attention layers (q_proj, v_proj, k_proj, o_proj)
- [x] Attach LoRA adapters to base model
- [x] Verify adapter is properly attached

#### **Step 3.3: Training Setup** ✅
- [x] Configure training arguments:
  - Epochs: 3
  - Learning rate: 3e-4
  - Batch size: 4
  - Gradient accumulation: 4
- [x] Set up Trainer with proper callbacks
- [x] Evaluation strategy configured

#### **Step 3.4: Train LoRA Adapter** ✅
- [x] Training script ready
- [x] Monitor training loss (logging configured)
- [x] Save checkpoints (every 100 steps)
- [x] Save final adapter to `outputs/lora_adapter/`

### **Phase 4: Post-Finetuning Evaluation** ✅

#### **Step 4.1: Load Fine-tuned Model** ✅
- [x] Script created (`src/phase4_run_post_eval.py`)
- [x] Load base model
- [x] Load LoRA adapter weights using PEFT
- [x] Verify model loads correctly

#### **Step 4.2: Re-run SST-2 Evaluation** ✅
- [x] Run same SST-2 evaluation as baseline
- [x] Save results to `outputs/eval_lora/sst2_results.json`
- [x] Compare with baseline (via visualization)

#### **Step 4.3: Re-run WikiText-2 Evaluation** ✅
- [x] Compute perplexity again
- [x] Save results to `outputs/eval_lora/wikitext2_ppl.json`
- [x] Compare with baseline (via visualization)

#### **Step 4.4: Re-run Probing Analysis** ✅
- [x] Extract hidden states from LoRA model
- [x] Train probes on same SST-2 examples
- [x] Evaluate probe accuracy per layer
- [x] Save results to `outputs/eval_lora/probing_results.json`

### **Phase 5: Visualization & Analysis** ✅

#### **Step 5.1: Create Visualizations** ✅
- [x] Script created (`src/phase5_viz.py`)
- [x] Plot probing accuracy by layer (baseline vs. LoRA)
  - X-axis: Layer number
  - Y-axis: Probe accuracy
  - Two lines: baseline and LoRA
- [x] Create bar chart comparing SST-2 accuracy (before vs. after)
- [x] Create bar chart comparing WikiText-2 perplexity
- [x] Save plots to `outputs/probing/layer_curve.png` and `metric_comparison.png`

#### **Step 5.2: Generate Comparison Table** ✅
- [x] Create summary table of all metrics (baseline vs. LoRA)
- [x] Export to CSV: `outputs/comparison_table.csv`
- [x] Include change percentages and interpretations

#### **Step 5.3: Analysis & Report**
- [x] Visualization script provides comparison data
- [ ] Analyze which layers changed most (use probing results)
- [ ] Identify layers that encode new knowledge
- [ ] Assess catastrophic forgetting (compare metrics)
- [ ] Document trade-offs between new learning and retention
- [ ] Write short report (2-3 pages) summarizing findings

---

## 📊 Expected Results

| Metric | Baseline | After LoRA | Change | Interpretation |
|--------|----------|------------|--------|----------------|
| SST-2 Accuracy | 0.77 | 0.84 | +0.07 | Better sentiment understanding |
| WikiText-2 PPL | 25.1 | 28.0 | +2.9 | Slight fluency loss |
| Probe@Layer12 | 0.72 | 0.85 | +0.13 | Stronger emotion representation |

---

## 🪶 Deliverables

1. ✅ Fine-tuned LoRA adapter weights (`outputs/lora_adapter/`)
2. ✅ Evaluation CSV/JSON results (`outputs/eval_baseline/`, `outputs/eval_lora/`)
3. ✅ Probing accuracy plot (`outputs/probing/layer_curve.png`)
4. ✅ Comparison table (`outputs/comparison_table.csv`)
5. ✅ Short report comparing pre/post fine-tuning behavior (2-3 pages)

---

## 🔄 Next Steps

**Start with Phase 0** - Set up the environment and project structure, then proceed through each phase sequentially. Each phase can be implemented and tested independently before moving to the next.
