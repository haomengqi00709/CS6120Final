#!/usr/bin/env python3
"""
Prepare WikiText-2 dataset for language modeling perplexity evaluation.
Downloads and processes the WikiText-2 dataset from HuggingFace.
"""

from datasets import load_dataset
import json
from pathlib import Path

def prepare_wikitext2():
    """Load and prepare WikiText-2 dataset for evaluation."""
    print("=" * 60)
    print("Preparing WikiText-2 Dataset")
    print("=" * 60)
    
    print("\n📥 Loading WikiText-2 dataset from HuggingFace...")
    try:
        dataset = load_dataset("wikitext", "wikitext-2-v1")
        print("✅ Dataset loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("   Make sure 'datasets' library is installed: pip install datasets")
        return False, None
    
    # Display dataset info
    print(f"\n📊 Dataset Structure:")
    print(f"   Train samples: {len(dataset['train'])}")
    print(f"   Validation samples: {len(dataset['validation'])}")
    print(f"   Test samples: {len(dataset['test'])}")
    
    # Calculate text statistics
    train_text = "\n".join([item['text'] for item in dataset['train'] if item['text'].strip()])
    val_text = "\n".join([item['text'] for item in dataset['validation'] if item['text'].strip()])
    
    train_chars = len(train_text)
    val_chars = len(val_text)
    train_words = len(train_text.split())
    val_words = len(val_text.split())
    
    print(f"\n📈 Text Statistics:")
    print(f"   Train set:")
    print(f"     Characters: {train_chars:,}")
    print(f"     Words: {train_words:,}")
    print(f"     Samples: {len(dataset['train'])}")
    print(f"   Validation set:")
    print(f"     Characters: {val_chars:,}")
    print(f"     Words: {val_words:,}")
    print(f"     Samples: {len(dataset['validation'])}")
    
    # Show sample entries
    print(f"\n📝 Sample Entries (first 3 from validation set):")
    print("-" * 60)
    val_samples = [item for item in dataset['validation'] if item['text'].strip()][:3]
    for i, example in enumerate(val_samples):
        text_preview = example['text'][:150].replace('\n', ' ')
        print(f"\nSample {i+1}:")
        print(f"  Text: {text_preview}{'...' if len(example['text']) > 150 else ''}")
    
    # Save dataset info
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "data" / "wikitext2"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    val_info = {
        "dataset": "WikiText-2",
        "version": "wikitext-2-v1",
        "num_train_samples": len(dataset['train']),
        "num_validation_samples": len(dataset['validation']),
        "num_test_samples": len(dataset['test']),
        "train_statistics": {
            "characters": train_chars,
            "words": train_words
        },
        "validation_statistics": {
            "characters": val_chars,
            "words": val_words
        },
        "sample_entries": [
            {
                "text": example['text'][:200].replace('\n', ' ')
            }
            for example in val_samples
        ]
    }
    
    info_path = output_dir / "dataset_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(val_info, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Dataset info saved to: {info_path}")
    print(f"\n✅ WikiText-2 dataset is ready for evaluation!")
    print(f"   Validation set will be used for perplexity calculation")
    
    return True, dataset

if __name__ == "__main__":
    success, dataset = prepare_wikitext2()
    if success:
        print("\n" + "=" * 60)
        print("✅ WikiText-2 preparation completed!")
        print("=" * 60)
        exit(0)
    else:
        exit(1)

