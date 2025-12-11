#!/usr/bin/env python3
"""
Phase 3: LoRA Fine-tuning
Fine-tunes the base model with LoRA adapters on the custom dataset.
"""

import torch
import json
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
# Import Trainer - handle potential version issues
try:
    from transformers import Trainer
except (ImportError, RuntimeError) as e:
    # If there's an import error, try reinstalling transformers
    print(f"⚠️  Import error with Trainer: {e}")
    print("   Try: pip install --upgrade transformers")
    raise
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import sys

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

def load_custom_dataset(dataset_path):
    """Load and parse the custom dataset from JSONL."""
    print(f"📥 Loading custom dataset from {dataset_path}...")
    
    entries = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    
    print(f"✅ Loaded {len(entries)} entries")
    return entries

def format_instruction_data(entries, tokenizer):
    """Format data for instruction fine-tuning using chat template."""
    print("📝 Formatting data for instruction fine-tuning...")
    
    formatted_texts = []
    for entry in entries:
        instruction = entry.get('instruction', '')
        response = entry.get('response', '')
        
        # Apply chat template
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response}
        ]
        
        # Format with chat template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False
        )
        
        formatted_texts.append(text)
    
    print(f"✅ Formatted {len(formatted_texts)} examples")
    return formatted_texts

def prepare_dataset(formatted_texts, tokenizer, max_length=512):
    """Tokenize and prepare dataset for training."""
    print("🔧 Tokenizing dataset...")

    def tokenize_function(examples):
        # Tokenize texts - when batched=True, examples['text'] is a list
        # Tokenizer returns dict with lists of lists
        tokenized = tokenizer(
            examples['text'],
            truncation=True,
            max_length=max_length,
            padding=False,  # Don't pad here - DataCollator will handle it
            return_tensors=None
        )
        # For causal LM, labels = input_ids (model shifts internally)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    # Create dataset
    dataset_dict = {'text': formatted_texts}
    dataset = Dataset.from_dict(dataset_dict)

    # Tokenize - use batched=True for efficiency
    # The map function will properly handle the batching
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        batch_size=100,  # Process in batches of 100
        remove_columns=['text'],
        desc="Tokenizing"
    )

    print(f"✅ Tokenized {len(tokenized_dataset)} examples")
    return tokenized_dataset

def setup_lora_config():
    """Configure LoRA parameters."""
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,  # LoRA rank
        lora_alpha=16,  # LoRA alpha
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj"
        ],
        bias="none",
    )
    return lora_config

def finetune_lora(
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    dataset_path=None,
    output_dir=None,
    num_epochs=3,
    learning_rate=3e-4,
    batch_size=4,
    gradient_accumulation_steps=4,
    max_length=512
):
    """
    Fine-tune model with LoRA adapters.
    
    Args:
        model_name: HuggingFace model identifier
        dataset_path: Path to custom dataset JSONL file
        output_dir: Directory to save LoRA adapter
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        batch_size: Batch size per device
        gradient_accumulation_steps: Gradient accumulation steps
        max_length: Maximum sequence length
    """
    print("=" * 60)
    print("Phase 3: LoRA Fine-tuning")
    print("=" * 60)
    
    # Set paths
    if dataset_path is None:
        dataset_path = project_root / "data" / "custom_dataset.jsonl"
    if output_dir is None:
        output_dir = project_root / "outputs" / "lora_adapter"
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer
    print(f"\n📥 Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    # Ensure padding is on the right side
    tokenizer.padding_side = "right"
    # Ensure tokenizer is fast (if available) for better performance
    if not hasattr(tokenizer, 'is_fast') or not tokenizer.is_fast:
        print("⚠️  Using slow tokenizer - consider using fast tokenizer for better performance")
    
    # Load custom dataset
    entries = load_custom_dataset(dataset_path)
    
    # Format data
    formatted_texts = format_instruction_data(entries, tokenizer)
    
    # Create train/val split (80/20)
    split_idx = int(len(formatted_texts) * 0.8)
    train_texts = formatted_texts[:split_idx]
    val_texts = formatted_texts[split_idx:]
    
    print(f"\n📊 Dataset Split:")
    print(f"   Train: {len(train_texts)} examples")
    print(f"   Validation: {len(val_texts)} examples")
    
    # Prepare datasets
    train_dataset = prepare_dataset(train_texts, tokenizer, max_length)
    val_dataset = prepare_dataset(val_texts, tokenizer, max_length)
    
    # Load base model
    print(f"\n📥 Loading base model: {model_name}")
    # Force CPU for training stability (MPS has numerical issues with LoRA)
    device = torch.device("cpu")
    dtype = torch.float32
    print(f"   ⚠️  Using CPU for training stability (avoids MPS NaN gradients)")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True
    )
    
    if device.type != "cuda":
        model = model.to(device)
    
    print(f"✅ Model loaded on {device}")
    
    # Setup LoRA
    print(f"\n🔧 Configuring LoRA adapters...")
    lora_config = setup_lora_config()
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    model.print_trainable_parameters()
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        fp16=False,  # Disable fp16 to avoid numerical instability
        bf16=False,
        logging_steps=10,
        eval_steps=50,
        save_steps=100,
        eval_strategy="steps",  # Use eval_strategy instead of evaluation_strategy
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        warmup_steps=10,
        max_grad_norm=1.0,  # Gradient clipping to prevent explosion
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,  # Disable for MPS compatibility
    )
    
    # Data collator - handles padding dynamically
    # DataCollatorForSeq2Seq is better for instruction fine-tuning
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print(f"\n🚀 Starting training...")
    print(f"   Epochs: {num_epochs}")
    print(f"   Learning rate: {learning_rate}")
    print(f"   Batch size: {batch_size} (effective: {batch_size * gradient_accumulation_steps})")
    print(f"   Device: {device}")
    
    trainer.train()
    
    # Save adapter
    print(f"\n💾 Saving LoRA adapter to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n✅ LoRA fine-tuning completed!")
    print(f"   Adapter saved to: {output_dir}")
    
    # Save training info
    # Convert sets to lists for JSON serialization
    target_modules = list(lora_config.target_modules) if isinstance(lora_config.target_modules, set) else lora_config.target_modules
    
    training_info = {
        "model_name": model_name,
        "dataset_path": str(dataset_path),
        "num_train_examples": len(train_texts),
        "num_val_examples": len(val_texts),
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "lora_config": {
            "r": lora_config.r,
            "alpha": lora_config.lora_alpha,
            "dropout": lora_config.lora_dropout,
            "target_modules": target_modules
        }
    }
    
    with open(output_dir / "training_info.json", 'w') as f:
        json.dump(training_info, f, indent=2, ensure_ascii=False)
    
    return model, tokenizer

def main():
    """Main entry point."""
    try:
        model, tokenizer = finetune_lora()
        print("\n✅ Phase 3 completed successfully!")
        return True
    except Exception as e:
        print(f"\n❌ Phase 3 failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

