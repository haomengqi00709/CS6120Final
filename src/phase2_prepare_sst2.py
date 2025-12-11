#!/usr/bin/env python3
"""
Prepare SST-2 dataset for sentiment classification evaluation.
Downloads and processes the SST-2 dataset from HuggingFace.
"""

from datasets import load_dataset
import json
from pathlib import Path

def prepare_sst2():
    """Load and prepare SST-2 dataset for evaluation."""
    print("=" * 60)
    print("Preparing SST-2 Dataset")
    print("=" * 60)
    
    print("\n📥 Loading SST-2 dataset from HuggingFace...")
    try:
        # Load SST-2 from GLUE benchmark
        dataset = load_dataset("glue", "sst2")
        print("✅ Dataset loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("   Make sure 'datasets' library is installed: pip install datasets")
        return False, None
    
    # Display dataset info
    print(f"\n📊 Dataset Structure:")
    print(f"   Train samples: {len(dataset['train'])}")
    print(f"   Validation samples: {len(dataset['validation'])}")
    print(f"   Test samples: {len(dataset.get('test', []))}")
    
    # Show sample entries
    print(f"\n📝 Sample Entries (first 3 from validation set):")
    print("-" * 60)
    # Access individual examples by index
    for i in range(min(3, len(dataset['validation']))):
        example = dataset['validation'][i]
        label_text = "positive" if example['label'] == 1 else "negative"
        print(f"\nSample {i+1}:")
        print(f"  Text: {example['sentence'][:100]}{'...' if len(example['sentence']) > 100 else ''}")
        print(f"  Label: {example['label']} ({label_text})")
    
    # Save a sample of validation set for reference (optional)
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "data" / "sst2"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save validation set info
    val_info = {
        "dataset": "SST-2",
        "source": "GLUE benchmark",
        "num_samples": len(dataset['validation']),
        "num_train": len(dataset['train']),
        "labels": {
            0: "negative",
            1: "positive"
        },
        "sample_entries": [
            {
                "sentence": dataset['validation'][i]['sentence'],
                "label": int(dataset['validation'][i]['label']),
                "label_text": "positive" if int(dataset['validation'][i]['label']) == 1 else "negative"
            }
            for i in range(min(5, len(dataset['validation'])))
        ]
    }
    
    info_path = output_dir / "dataset_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(val_info, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Dataset info saved to: {info_path}")
    print(f"\n✅ SST-2 dataset is ready for evaluation!")
    print(f"   Validation set will be used for evaluation ({len(dataset['validation'])} samples)")
    
    return True, dataset

if __name__ == "__main__":
    success, dataset = prepare_sst2()
    if success:
        print("\n" + "=" * 60)
        print("✅ SST-2 preparation completed!")
        print("=" * 60)
        exit(0)
    else:
        exit(1)

