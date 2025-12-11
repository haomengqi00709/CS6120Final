# Data Directory

This directory contains all datasets used in the project.

## Structure

- `custom_dataset.jsonl` - Custom instruction-response pairs for LoRA fine-tuning (20-50 examples)
- `README.md` - This file

## Datasets

### SST-2
- **Source**: HuggingFace `glue` dataset
- **Purpose**: Sentiment classification evaluation
- **Usage**: Loaded automatically via `datasets` library

### WikiText-2
- **Source**: HuggingFace `wikitext` dataset
- **Purpose**: Language modeling perplexity evaluation
- **Usage**: Loaded automatically via `datasets` library

### Custom Dataset
- **Format**: JSONL (one JSON object per line)
- **Schema**:
  ```json
  {"instruction": "Question or instruction text", "response": "Answer or response text"}
  ```
擴充されたプロンプトテンプレートを使用して、ユーザーとアシスタントの会話を構築

