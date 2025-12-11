# Dataset Preparation Guide

This guide explains how to prepare SST-2 and WikiText-2 datasets for evaluation.

## Prerequisites

First, make sure you have installed the required dependencies:

```bash
pip install -r requirements.txt
```

This will install the `datasets` library from HuggingFace, which is needed to download and load the datasets.

## Preparing Datasets

### Option 1: Prepare All Datasets at Once

Run the combined preparation script:

```bash
python3 src/prepare_all_datasets.py
```

This will:
1. Download and prepare SST-2 dataset
2. Download and prepare WikiText-2 dataset
3. Save dataset info to `data/sst2/` and `data/wikitext2/` directories

### Option 2: Prepare Datasets Individually

#### SST-2 Dataset (Sentiment Classification)

```bash
python3 src/prepare_sst2.py
```

**What it does:**
- Downloads SST-2 from GLUE benchmark via HuggingFace
- Displays dataset statistics (train/validation/test splits)
- Shows sample entries
- Saves dataset info to `data/sst2/dataset_info.json`

**Dataset Details:**
- Purpose: Sentiment classification (binary: positive/negative)
- Evaluation metric: Accuracy
- Usage: Will be used in Phase 2 for baseline evaluation and probing

#### WikiText-2 Dataset (Language Modeling)

```bash
python3 src/prepare_wikitext2.py
```

**What it does:**
- Downloads WikiText-2 from HuggingFace
- Calculates text statistics (characters, words, samples)
- Shows sample entries
- Saves dataset info to `data/wikitext2/dataset_info.json`

**Dataset Details:**
- Purpose: Language modeling perplexity evaluation
- Evaluation metric: Perplexity (lower is better)
- Usage: Will be used in Phase 2 for baseline evaluation

## Dataset Locations

After preparation, you'll have:

```
data/
├── sst2/
│   └── dataset_info.json          # SST-2 metadata and samples
├── wikitext2/
│   └── dataset_info.json          # WikiText-2 metadata and samples
└── custom_dataset.jsonl           # Your custom fine-tuning dataset
```

**Note:** The actual datasets are downloaded on-the-fly from HuggingFace when you run the evaluation scripts. The `dataset_info.json` files just store metadata and sample entries for reference.

## Next Steps

Once datasets are prepared:

1. **Phase 2 - Baseline Evaluation**: Use these datasets to evaluate the base model before LoRA fine-tuning
   - SST-2 for sentiment classification accuracy
   - WikiText-2 for perplexity calculation
   - Both for probing analysis

2. **Phase 4 - Post-Finetuning Evaluation**: Re-run the same evaluations after LoRA fine-tuning to compare results

## Troubleshooting

### "ModuleNotFoundError: No module named 'datasets'"
- Solution: Install dependencies with `pip install -r requirements.txt`

### "ConnectionError" or download failures
- Solution: Check your internet connection. HuggingFace datasets require internet access to download

### Large download size
- SST-2: ~1 MB
- WikiText-2: ~4 MB
- Total: ~5 MB

Both datasets will be cached in `~/.cache/huggingface/datasets/` after first download.


