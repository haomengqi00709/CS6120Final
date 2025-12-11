#!/usr/bin/env python3
"""
Ablation study: Train LoRA with different ranks and compare performance.
"""

import sys
from pathlib import Path
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import Dataset
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# Add src to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))


def load_and_prepare_data(tokenizer, max_length=512):
    """Load and prepare custom dataset."""
    from phase3_finetune_lora import load_custom_dataset, format_instruction_data, prepare_dataset

    # Load data
    print("📥 Loading custom dataset...")
    data = load_custom_dataset(project_root / "data" / "custom_dataset.jsonl")
    print(f"✅ Loaded {len(data)} entries")

    # Format
    print("📝 Formatting data...")
    formatted_data = format_instruction_data(data, tokenizer)

    # Split
    train_size = int(0.8 * len(formatted_data))
    train_data = formatted_data[:train_size]
    val_data = formatted_data[train_size:]
    print(f"📊 Train: {len(train_data)}, Val: {len(val_data)}")

    # Prepare datasets
    train_dataset = prepare_dataset(train_data, tokenizer, max_length)
    val_dataset = prepare_dataset(val_data, tokenizer, max_length)

    return train_dataset, val_dataset


def train_lora_with_config(rank, alpha_multiplier=2, output_base_dir=None):
    """Train LoRA with specific rank configuration."""
    from transformers import DataCollatorForSeq2Seq

    print("\n" + "="*80)
    print(f"Training LoRA with rank={rank}, alpha={rank * alpha_multiplier}")
    print("="*80)

    # Model configuration
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    device = torch.device("cpu")  # CPU for stability
    dtype = torch.float32

    # Load tokenizer and data
    print("\n📥 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset, val_dataset = load_and_prepare_data(tokenizer)

    # Load base model
    print(f"\n📥 Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device
    )
    print(f"✅ Model loaded on {device}")

    # Configure LoRA
    print(f"\n🔧 Configuring LoRA (r={rank}, alpha={rank * alpha_multiplier})...")
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank * alpha_multiplier,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    # Get trainable params count
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )

    # Training arguments
    output_dir = output_base_dir / f"lora_r{rank}"
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=3e-4,
        warmup_steps=0,
        logging_steps=10,
        save_strategy="no",  # Don't save intermediate checkpoints
        fp16=False,
        max_grad_norm=1.0,
        report_to="none",
    )

    # Train
    print("\n🚀 Starting training...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    train_result = trainer.train()

    # Extract training stats
    final_loss = train_result.metrics.get('train_loss', None)
    training_time = train_result.metrics.get('train_runtime', None)

    # Save adapter
    print(f"\n💾 Saving adapter...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training info
    training_info = {
        'rank': rank,
        'alpha': rank * alpha_multiplier,
        'trainable_params': trainable_params,
        'total_params': total_params,
        'trainable_percentage': (trainable_params / total_params) * 100,
        'final_loss': final_loss,
        'training_time': training_time,
        'epochs': 3
    }

    with open(output_dir / "training_info.json", 'w') as f:
        json.dump(training_info, f, indent=2)

    print(f"✅ Training completed for r={rank}")
    print(f"   Trainable params: {trainable_params:,} ({training_info['trainable_percentage']:.3f}%)")
    print(f"   Final loss: {final_loss:.4f}")
    print(f"   Training time: {training_time:.1f}s")

    return training_info


def evaluate_lora_adapter(rank, adapter_dir, max_samples=None):
    """Evaluate a LoRA adapter on SST-2."""
    from phase2_eval_sst2 import evaluate_sst2

    print(f"\n📊 Evaluating LoRA (r={rank}) on SST-2...")

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    device = torch.device("cpu")

    # Load base model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map=device
    )

    # Load adapter
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    # Evaluate
    accuracy, results = evaluate_sst2(
        model, tokenizer, device,
        max_samples=max_samples,
        output_dir=None  # Don't save detailed results
    )

    print(f"✅ SST-2 Accuracy (r={rank}): {accuracy*100:.2f}%")

    return accuracy


def create_ablation_visualizations(all_results, output_dir):
    """Create comprehensive ablation study visualizations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ranks = [r['rank'] for r in all_results]
    trainable_params = [r['trainable_params'] for r in all_results]
    trainable_pct = [r['trainable_percentage'] for r in all_results]
    sst2_accuracies = [r['sst2_accuracy'] * 100 for r in all_results]
    final_losses = [r['final_loss'] for r in all_results]

    # 1. Accuracy vs Rank
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ranks, sst2_accuracies, marker='o', linewidth=3, markersize=10,
            color='#2E86AB', label='SST-2 Accuracy')
    ax.set_xlabel('LoRA Rank (r)', fontsize=13, fontweight='bold')
    ax.set_ylabel('SST-2 Accuracy (%)', fontsize=13, fontweight='bold')
    ax.set_title('Ablation Study: Performance vs LoRA Rank',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks(ranks)

    # Add value labels
    for r, acc in zip(ranks, sst2_accuracies):
        ax.annotate(f'{acc:.2f}%',
                    xy=(r, acc),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=10,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.4))

    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_vs_rank.png", dpi=300, bbox_inches='tight')
    print(f"✅ Saved: accuracy_vs_rank.png")
    plt.close()

    # 2. Parameter Efficiency
    fig, ax1 = plt.subplots(figsize=(12, 6))

    color1 = '#2E86AB'
    ax1.set_xlabel('LoRA Rank (r)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('SST-2 Accuracy (%)', fontsize=13, fontweight='bold', color=color1)
    line1 = ax1.plot(ranks, sst2_accuracies, marker='o', linewidth=3, markersize=10,
                     color=color1, label='SST-2 Accuracy')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_xticks(ranks)

    ax2 = ax1.twinx()
    color2 = '#F18F01'
    ax2.set_ylabel('Trainable Parameters (%)', fontsize=13, fontweight='bold', color=color2)
    line2 = ax2.plot(ranks, trainable_pct, marker='s', linewidth=3, markersize=10,
                     color=color2, label='Trainable %')
    ax2.tick_params(axis='y', labelcolor=color2)

    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=11)

    ax1.set_title('Parameter Efficiency: Accuracy vs Trainable Parameters',
                  fontsize=15, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_dir / "parameter_efficiency.png", dpi=300, bbox_inches='tight')
    print(f"✅ Saved: parameter_efficiency.png")
    plt.close()

    # 3. Training Loss vs Rank
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ranks, final_losses, marker='d', linewidth=3, markersize=10,
            color='#A23B72')
    ax.set_xlabel('LoRA Rank (r)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Final Training Loss', fontsize=13, fontweight='bold')
    ax.set_title('Training Convergence vs LoRA Rank',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xticks(ranks)

    for r, loss in zip(ranks, final_losses):
        ax.annotate(f'{loss:.3f}',
                    xy=(r, loss),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=10,
                    fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / "loss_vs_rank.png", dpi=300, bbox_inches='tight')
    print(f"✅ Saved: loss_vs_rank.png")
    plt.close()

    # 4. Comprehensive comparison bar chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Accuracy
    axes[0, 0].bar(ranks, sst2_accuracies, color='#2E86AB', alpha=0.8, edgecolor='black')
    axes[0, 0].set_title('SST-2 Accuracy by Rank', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Rank (r)', fontsize=11)
    axes[0, 0].set_ylabel('Accuracy (%)', fontsize=11)
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    # Trainable params
    axes[0, 1].bar(ranks, trainable_params, color='#F18F01', alpha=0.8, edgecolor='black')
    axes[0, 1].set_title('Trainable Parameters by Rank', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Rank (r)', fontsize=11)
    axes[0, 1].set_ylabel('Parameters', fontsize=11)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    axes[0, 1].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))

    # Final loss
    axes[1, 0].bar(ranks, final_losses, color='#A23B72', alpha=0.8, edgecolor='black')
    axes[1, 0].set_title('Final Training Loss by Rank', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Rank (r)', fontsize=11)
    axes[1, 0].set_ylabel('Loss', fontsize=11)
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # Efficiency (accuracy per parameter)
    efficiency = [acc / (params / 1e6) for acc, params in zip(sst2_accuracies, trainable_params)]
    axes[1, 1].bar(ranks, efficiency, color='#6A994E', alpha=0.8, edgecolor='black')
    axes[1, 1].set_title('Efficiency (Accuracy per Million Parameters)', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Rank (r)', fontsize=11)
    axes[1, 1].set_ylabel('Accuracy / Million Params', fontsize=11)
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_dir / "comprehensive_comparison.png", dpi=300, bbox_inches='tight')
    print(f"✅ Saved: comprehensive_comparison.png")
    plt.close()


def create_summary_report(all_results, output_dir):
    """Create text summary of ablation study."""
    output_dir = Path(output_dir)

    report_path = output_dir / "ablation_study_summary.txt"

    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("LoRA Ablation Study: Effect of Rank on Performance\n")
        f.write("="*80 + "\n\n")

        f.write("Configuration:\n")
        f.write("  Model: Qwen/Qwen2.5-0.5B-Instruct\n")
        f.write("  Dataset: Custom (213 examples, 170 train / 43 val)\n")
        f.write("  Epochs: 3\n")
        f.write("  Learning Rate: 3e-4\n")
        f.write("  Evaluation: SST-2 sentiment classification\n\n")

        f.write("Results by Rank:\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Rank':<8} {'Alpha':<8} {'Trainable':<15} {'%':<10} {'Loss':<10} {'SST-2 Acc':<12}\n")
        f.write("-"*80 + "\n")

        for r in all_results:
            f.write(f"{r['rank']:<8} {r['alpha']:<8} {r['trainable_params']:<15,} "
                    f"{r['trainable_percentage']:<10.3f} {r['final_loss']:<10.4f} "
                    f"{r['sst2_accuracy']*100:<12.2f}\n")

        f.write("\n" + "="*80 + "\n\n")

        # Find best configuration
        best_acc = max(all_results, key=lambda x: x['sst2_accuracy'])
        best_efficiency = max(all_results,
                             key=lambda x: x['sst2_accuracy'] / (x['trainable_params'] / 1e6))

        f.write("Key Findings:\n\n")
        f.write(f"Best Accuracy:\n")
        f.write(f"  Rank: {best_acc['rank']}\n")
        f.write(f"  SST-2 Accuracy: {best_acc['sst2_accuracy']*100:.2f}%\n")
        f.write(f"  Trainable Parameters: {best_acc['trainable_params']:,} ({best_acc['trainable_percentage']:.3f}%)\n\n")

        f.write(f"Most Efficient (Accuracy per Million Parameters):\n")
        efficiency_score = best_efficiency['sst2_accuracy'] / (best_efficiency['trainable_params'] / 1e6)
        f.write(f"  Rank: {best_efficiency['rank']}\n")
        f.write(f"  Efficiency Score: {efficiency_score:.2f}\n")
        f.write(f"  SST-2 Accuracy: {best_efficiency['sst2_accuracy']*100:.2f}%\n")
        f.write(f"  Trainable Parameters: {best_efficiency['trainable_params']:,}\n\n")

        # Diminishing returns analysis
        f.write("Diminishing Returns Analysis:\n")
        sorted_results = sorted(all_results, key=lambda x: x['rank'])
        for i in range(1, len(sorted_results)):
            prev = sorted_results[i-1]
            curr = sorted_results[i]
            param_increase = curr['trainable_params'] - prev['trainable_params']
            acc_increase = (curr['sst2_accuracy'] - prev['sst2_accuracy']) * 100
            f.write(f"  r={prev['rank']} → r={curr['rank']}: "
                    f"+{param_increase:,} params → {acc_increase:+.2f}% accuracy\n")

        f.write("\n" + "="*80 + "\n")

    print(f"✅ Saved summary: {report_path}")

    # Save JSON
    json_path = output_dir / "ablation_results.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"✅ Saved JSON: {json_path}")


def main():
    """Main function."""
    print("\n" + "="*80)
    print("LoRA Ablation Study: Training with Different Ranks")
    print("="*80)

    # Configuration
    ranks_to_test = [4, 8, 16, 32]
    output_base_dir = Path("outputs/ablation_study")
    output_base_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Train each configuration
    for rank in ranks_to_test:
        try:
            training_info = train_lora_with_config(
                rank=rank,
                alpha_multiplier=2,
                output_base_dir=output_base_dir
            )

            # Evaluate
            adapter_dir = output_base_dir / f"lora_r{rank}"
            sst2_accuracy = evaluate_lora_adapter(
                rank=rank,
                adapter_dir=adapter_dir,
                max_samples=None  # Evaluate on full SST-2 validation set
            )

            # Combine results
            training_info['sst2_accuracy'] = sst2_accuracy
            all_results.append(training_info)

            # Save intermediate results
            with open(output_base_dir / "ablation_results.json", 'w') as f:
                json.dump(all_results, f, indent=2)

        except Exception as e:
            print(f"❌ Error training rank {rank}: {e}")
            continue

    if not all_results:
        print("❌ No successful training runs!")
        return

    # Create visualizations
    print("\n" + "="*80)
    print("Creating Ablation Study Visualizations")
    print("="*80)
    create_ablation_visualizations(all_results, output_base_dir)

    # Create summary
    print("\n" + "="*80)
    print("Creating Summary Report")
    print("="*80)
    create_summary_report(all_results, output_base_dir)

    print("\n" + "="*80)
    print("✅ Ablation study completed!")
    print("="*80)
    print(f"\nResults saved to: {output_base_dir}/")
    print("  - lora_r{4,8,16,32}/ (trained adapters)")
    print("  - accuracy_vs_rank.png")
    print("  - parameter_efficiency.png")
    print("  - loss_vs_rank.png")
    print("  - comprehensive_comparison.png")
    print("  - ablation_study_summary.txt")
    print("  - ablation_results.json")


if __name__ == "__main__":
    main()
