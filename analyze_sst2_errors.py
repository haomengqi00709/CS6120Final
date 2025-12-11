#!/usr/bin/env python3
"""
Error analysis for SST-2 sentiment classification.
Compare baseline vs LoRA performance on specific examples.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict


def load_results():
    """Load SST-2 detailed results for both baseline and LoRA."""
    baseline_path = Path("outputs/eval_baseline/sst2_detailed_results.json")
    lora_path = Path("outputs/eval_lora/sst2_detailed_results.json")

    with open(baseline_path, 'r') as f:
        baseline_data = json.load(f)

    with open(lora_path, 'r') as f:
        lora_data = json.load(f)

    # Extract the 'all_results' list
    baseline = baseline_data['all_results']
    lora = lora_data['all_results']

    return baseline, lora


def analyze_errors(baseline, lora):
    """Analyze error patterns and changes."""

    # Categorize examples
    both_correct = []
    both_wrong = []
    baseline_wrong_lora_correct = []  # Improvements
    baseline_correct_lora_wrong = []  # Regressions

    total = len(baseline)

    for i in range(total):
        b_correct = baseline[i]['predicted_label'] == baseline[i]['true_label']
        l_correct = lora[i]['predicted_label'] == lora[i]['true_label']

        example = {
            'text': baseline[i]['text'],
            'true_label': baseline[i]['true_label'],
            'baseline_pred': baseline[i]['predicted_label'],
            'lora_pred': lora[i]['predicted_label'],
            'index': i
        }

        if b_correct and l_correct:
            both_correct.append(example)
        elif not b_correct and not l_correct:
            both_wrong.append(example)
        elif not b_correct and l_correct:
            baseline_wrong_lora_correct.append(example)
        elif b_correct and not l_correct:
            baseline_correct_lora_wrong.append(example)

    return {
        'both_correct': both_correct,
        'both_wrong': both_wrong,
        'improvements': baseline_wrong_lora_correct,
        'regressions': baseline_correct_lora_wrong,
        'total': total
    }


def create_visualizations(analysis, output_dir):
    """Create visualization of error patterns."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Performance comparison pie chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Baseline errors
    baseline_correct = len(analysis['both_correct']) + len(analysis['regressions'])
    baseline_wrong = len(analysis['improvements']) + len(analysis['both_wrong'])

    axes[0].pie([baseline_correct, baseline_wrong],
                labels=['Correct', 'Wrong'],
                autopct='%1.1f%%',
                colors=['#6A994E', '#BC4749'],
                startangle=90,
                textprops={'fontsize': 14, 'fontweight': 'bold'})
    axes[0].set_title(f'Baseline Model\nAccuracy: {baseline_correct}/{analysis["total"]} = {baseline_correct/analysis["total"]*100:.2f}%',
                      fontsize=14, fontweight='bold', pad=20)

    # LoRA errors
    lora_correct = len(analysis['both_correct']) + len(analysis['improvements'])
    lora_wrong = len(analysis['regressions']) + len(analysis['both_wrong'])

    axes[1].pie([lora_correct, lora_wrong],
                labels=['Correct', 'Wrong'],
                autopct='%1.1f%%',
                colors=['#6A994E', '#BC4749'],
                startangle=90,
                textprops={'fontsize': 14, 'fontweight': 'bold'})
    axes[1].set_title(f'LoRA Fine-tuned Model\nAccuracy: {lora_correct}/{analysis["total"]} = {lora_correct/analysis["total"]*100:.2f}%',
                      fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    pie_path = output_dir / "accuracy_comparison.png"
    plt.savefig(pie_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved accuracy comparison: {pie_path}")
    plt.close()

    # 2. Change analysis bar chart
    categories = ['Both Correct', 'Improvements\n(B→L)', 'Regressions\n(L→B)', 'Both Wrong']
    counts = [
        len(analysis['both_correct']),
        len(analysis['improvements']),
        len(analysis['regressions']),
        len(analysis['both_wrong'])
    ]
    colors = ['#6A994E', '#2E86AB', '#F18F01', '#BC4749']

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.bar(categories, counts, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    ax.set_ylabel('Number of Examples', fontsize=13, fontweight='bold')
    ax.set_title('SST-2 Performance Change Analysis: Baseline → LoRA',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    # Add value labels and percentages
    for bar, count in zip(bars, counts):
        pct = (count / analysis['total']) * 100
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    change_path = output_dir / "performance_changes.png"
    plt.savefig(change_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved performance changes: {change_path}")
    plt.close()

    # 3. Net improvement visualization
    net_improvement = len(analysis['improvements']) - len(analysis['regressions'])
    improvement_rate = (net_improvement / analysis['total']) * 100

    fig, ax = plt.subplots(figsize=(10, 6))

    improvements = len(analysis['improvements'])
    regressions = len(analysis['regressions'])

    x = ['Improvements', 'Regressions', 'Net Change']
    y = [improvements, regressions, net_improvement]
    colors_net = ['#2E86AB', '#F18F01', '#6A994E' if net_improvement >= 0 else '#BC4749']

    bars = ax.bar(x, y, color=colors_net, alpha=0.8, edgecolor='black', linewidth=2)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.set_ylabel('Number of Examples', fontsize=13, fontweight='bold')
    ax.set_title(f'Net Improvement from LoRA Fine-tuning\n({improvement_rate:+.2f}% of total examples)',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    # Add value labels
    for bar, val in zip(bars, y):
        height = bar.get_height()
        va = 'bottom' if val >= 0 else 'top'
        y_offset = 2 if val >= 0 else -2
        ax.text(bar.get_x() + bar.get_width()/2., height + y_offset,
                f'{val:+d}' if val != abs(val) else f'{val}',
                ha='center', va=va, fontsize=13, fontweight='bold')

    plt.tight_layout()
    net_path = output_dir / "net_improvement.png"
    plt.savefig(net_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved net improvement plot: {net_path}")
    plt.close()


def create_example_report(analysis, output_dir):
    """Create detailed report with example cases."""
    output_dir = Path(output_dir)

    report_path = output_dir / "error_analysis_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("SST-2 Error Analysis: Baseline vs LoRA Fine-tuned Model\n")
        f.write("="*80 + "\n\n")

        f.write(f"Total Examples: {analysis['total']}\n\n")

        # Summary statistics
        baseline_acc = (len(analysis['both_correct']) + len(analysis['regressions'])) / analysis['total']
        lora_acc = (len(analysis['both_correct']) + len(analysis['improvements'])) / analysis['total']

        f.write("Performance Summary:\n")
        f.write(f"  Baseline Accuracy: {baseline_acc*100:.2f}%\n")
        f.write(f"  LoRA Accuracy: {lora_acc*100:.2f}%\n")
        f.write(f"  Improvement: {(lora_acc - baseline_acc)*100:.2f}%\n\n")

        f.write("Change Breakdown:\n")
        f.write(f"  Both Correct: {len(analysis['both_correct'])} ({len(analysis['both_correct'])/analysis['total']*100:.1f}%)\n")
        f.write(f"  Improvements (Baseline Wrong → LoRA Correct): {len(analysis['improvements'])} ({len(analysis['improvements'])/analysis['total']*100:.1f}%)\n")
        f.write(f"  Regressions (Baseline Correct → LoRA Wrong): {len(analysis['regressions'])} ({len(analysis['regressions'])/analysis['total']*100:.1f}%)\n")
        f.write(f"  Both Wrong: {len(analysis['both_wrong'])} ({len(analysis['both_wrong'])/analysis['total']*100:.1f}%)\n\n")

        net_improvement = len(analysis['improvements']) - len(analysis['regressions'])
        f.write(f"Net Improvement: {net_improvement:+d} examples ({net_improvement/analysis['total']*100:+.2f}%)\n\n")

        f.write("="*80 + "\n\n")

        # Examples of improvements
        f.write("EXAMPLES OF IMPROVEMENTS (Baseline Wrong → LoRA Correct)\n")
        f.write("="*80 + "\n\n")

        for i, example in enumerate(analysis['improvements'][:10], 1):
            f.write(f"Example {i}:\n")
            f.write(f"  Text: {example['text']}\n")
            f.write(f"  True Label: {example['true_label']}\n")
            f.write(f"  Baseline Predicted: {example['baseline_pred']} ❌\n")
            f.write(f"  LoRA Predicted: {example['lora_pred']} ✅\n\n")

        if len(analysis['improvements']) > 10:
            f.write(f"... and {len(analysis['improvements']) - 10} more improvements\n\n")

        f.write("="*80 + "\n\n")

        # Examples of regressions
        f.write("EXAMPLES OF REGRESSIONS (Baseline Correct → LoRA Wrong)\n")
        f.write("="*80 + "\n\n")

        for i, example in enumerate(analysis['regressions'][:10], 1):
            f.write(f"Example {i}:\n")
            f.write(f"  Text: {example['text']}\n")
            f.write(f"  True Label: {example['true_label']}\n")
            f.write(f"  Baseline Predicted: {example['baseline_pred']} ✅\n")
            f.write(f"  LoRA Predicted: {example['lora_pred']} ❌\n\n")

        if len(analysis['regressions']) > 10:
            f.write(f"... and {len(analysis['regressions']) - 10} more regressions\n\n")

        f.write("="*80 + "\n\n")

        # Examples where both failed
        f.write("EXAMPLES WHERE BOTH MODELS FAILED\n")
        f.write("="*80 + "\n\n")

        for i, example in enumerate(analysis['both_wrong'][:10], 1):
            f.write(f"Example {i}:\n")
            f.write(f"  Text: {example['text']}\n")
            f.write(f"  True Label: {example['true_label']}\n")
            f.write(f"  Baseline Predicted: {example['baseline_pred']} ❌\n")
            f.write(f"  LoRA Predicted: {example['lora_pred']} ❌\n\n")

        if len(analysis['both_wrong']) > 10:
            f.write(f"... and {len(analysis['both_wrong']) - 10} more difficult cases\n\n")

        f.write("="*80 + "\n")

    print(f"✅ Saved error analysis report: {report_path}")

    # Save JSON
    json_path = output_dir / "error_analysis_data.json"
    # Convert to serializable format
    analysis_data = {
        'summary': {
            'total': analysis['total'],
            'baseline_accuracy': baseline_acc,
            'lora_accuracy': lora_acc,
            'both_correct': len(analysis['both_correct']),
            'improvements': len(analysis['improvements']),
            'regressions': len(analysis['regressions']),
            'both_wrong': len(analysis['both_wrong']),
            'net_improvement': net_improvement
        },
        'improvement_examples': analysis['improvements'][:20],
        'regression_examples': analysis['regressions'][:20],
        'difficult_examples': analysis['both_wrong'][:20]
    }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(analysis_data, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved error analysis JSON: {json_path}")


def main():
    """Main function."""
    print("\n" + "="*80)
    print("SST-2 Error Analysis: Baseline vs LoRA")
    print("="*80 + "\n")

    # Load results
    print("📥 Loading SST-2 detailed results...")
    baseline, lora = load_results()
    print(f"   Loaded {len(baseline)} examples")

    # Analyze
    print("\n📊 Analyzing error patterns...")
    analysis = analyze_errors(baseline, lora)
    print(f"   Both Correct: {len(analysis['both_correct'])}")
    print(f"   Improvements: {len(analysis['improvements'])}")
    print(f"   Regressions: {len(analysis['regressions'])}")
    print(f"   Both Wrong: {len(analysis['both_wrong'])}")

    # Visualize
    print("\n📈 Creating visualizations...")
    output_dir = Path("outputs/error_analysis")
    create_visualizations(analysis, output_dir)

    # Report
    print("\n📝 Creating detailed report...")
    create_example_report(analysis, output_dir)

    print("\n" + "="*80)
    print("✅ Error analysis completed!")
    print("="*80)
    print(f"\nResults saved to: {output_dir}/")
    print("  - accuracy_comparison.png (baseline vs LoRA accuracy)")
    print("  - performance_changes.png (change breakdown)")
    print("  - net_improvement.png (improvements vs regressions)")
    print("  - error_analysis_report.txt (detailed examples)")
    print("  - error_analysis_data.json (structured data)")
    print()


if __name__ == "__main__":
    main()
