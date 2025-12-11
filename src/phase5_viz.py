#!/usr/bin/env python3
"""
Phase 5: Visualization & Analysis
Creates comparison plots and analysis visualizations.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

def load_results(baseline_dir, lora_dir):
    """Load baseline and LoRA evaluation results."""
    results = {}
    
    # SST-2
    baseline_sst2 = baseline_dir / "sst2_results.json"
    lora_sst2 = lora_dir / "sst2_results.json"
    
    if baseline_sst2.exists():
        with open(baseline_sst2) as f:
            results['baseline_sst2'] = json.load(f)
    if lora_sst2.exists():
        with open(lora_sst2) as f:
            results['lora_sst2'] = json.load(f)
    
    # WikiText-2
    baseline_ppl = baseline_dir / "wikitext2_ppl.json"
    lora_ppl = lora_dir / "wikitext2_ppl.json"
    
    if baseline_ppl.exists():
        with open(baseline_ppl) as f:
            results['baseline_ppl'] = json.load(f)
    if lora_ppl.exists():
        with open(lora_ppl) as f:
            results['lora_ppl'] = json.load(f)
    
    # Probing
    baseline_probing = baseline_dir / "probing_results.json"
    lora_probing = lora_dir / "probing_results.json"
    
    if baseline_probing.exists():
        with open(baseline_probing) as f:
            results['baseline_probing'] = json.load(f)
    if lora_probing.exists():
        with open(lora_probing) as f:
            results['lora_probing'] = json.load(f)
    
    return results

def plot_probing_comparison(results, output_path):
    """Plot probing accuracy by layer (baseline vs. LoRA)."""
    if 'baseline_probing' not in results or 'lora_probing' not in results:
        print("⚠️  Missing probing results, skipping plot")
        return
    
    baseline = results['baseline_probing']
    lora = results['lora_probing']
    
    # Extract layer accuracies
    baseline_layers = []
    baseline_accs = []
    lora_layers = []
    lora_accs = []
    
    for layer_info in baseline.get('layer_details', []):
        baseline_layers.append(layer_info['layer'])
        baseline_accs.append(layer_info['accuracy'])
    
    for layer_info in lora.get('layer_details', []):
        lora_layers.append(layer_info['layer'])
        lora_accs.append(layer_info['accuracy'])
    
    # Create plot
    plt.figure(figsize=(12, 6))
    plt.plot(baseline_layers, baseline_accs, 'o-', label='Baseline', linewidth=2, markersize=6)
    plt.plot(lora_layers, lora_accs, 's-', label='After LoRA', linewidth=2, markersize=6)
    
    plt.xlabel('Layer Number', fontsize=12)
    plt.ylabel('Probing Accuracy', fontsize=12)
    plt.title('Probing Accuracy by Layer: Baseline vs. LoRA', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved probing comparison plot: {output_path}")
    plt.close()

def plot_metric_comparison(results, output_path):
    """Plot bar chart comparing SST-2 accuracy and WikiText-2 perplexity."""
    metrics = []
    values_baseline = []
    values_lora = []
    
    # SST-2 Accuracy
    if 'baseline_sst2' in results and 'lora_sst2' in results:
        metrics.append('SST-2\nAccuracy')
        values_baseline.append(results['baseline_sst2'].get('accuracy', 0) * 100)
        values_lora.append(results['lora_sst2'].get('accuracy', 0) * 100)
    
    # WikiText-2 Perplexity (median)
    if 'baseline_ppl' in results and 'lora_ppl' in results:
        metrics.append('WikiText-2\nPerplexity\n(median)')
        values_baseline.append(results['baseline_ppl'].get('median_perplexity', 0))
        values_lora.append(results['lora_ppl'].get('median_perplexity', 0))
    
    if not metrics:
        print("⚠️  Missing results, skipping metric comparison")
        return
    
    # Create plot
    x = range(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar([i - width/2 for i in x], values_baseline, width, label='Baseline', alpha=0.8)
    bars2 = ax.bar([i + width/2 for i in x], values_lora, width, label='After LoRA', alpha=0.8)
    
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Metric Comparison: Baseline vs. LoRA', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved metric comparison plot: {output_path}")
    plt.close()

def create_comparison_table(results, output_path):
    """Create comparison table CSV."""
    rows = []
    
    # SST-2 Accuracy
    if 'baseline_sst2' in results and 'lora_sst2' in results:
        baseline_acc = results['baseline_sst2'].get('accuracy', 0)
        lora_acc = results['lora_sst2'].get('accuracy', 0)
        change = lora_acc - baseline_acc
        change_pct = (change / baseline_acc * 100) if baseline_acc > 0 else 0
        
        rows.append({
            'Metric': 'SST-2 Accuracy',
            'Baseline': f"{baseline_acc:.4f}",
            'After LoRA': f"{lora_acc:.4f}",
            'Change': f"{change:+.4f}",
            'Change %': f"{change_pct:+.2f}%",
            'Interpretation': 'Better' if change > 0 else 'Worse' if change < 0 else 'Same'
        })
    
    # WikiText-2 Perplexity (median)
    if 'baseline_ppl' in results and 'lora_ppl' in results:
        baseline_ppl = results['baseline_ppl'].get('median_perplexity', 0)
        lora_ppl = results['lora_ppl'].get('median_perplexity', 0)
        change = lora_ppl - baseline_ppl
        change_pct = (change / baseline_ppl * 100) if baseline_ppl > 0 else 0
        
        rows.append({
            'Metric': 'WikiText-2 Perplexity (median)',
            'Baseline': f"{baseline_ppl:.2f}",
            'After LoRA': f"{lora_ppl:.2f}",
            'Change': f"{change:+.2f}",
            'Change %': f"{change_pct:+.2f}%",
            'Interpretation': 'Better' if change < 0 else 'Worse' if change > 0 else 'Same'
        })
    
    # Probing Best Layer
    if 'baseline_probing' in results and 'lora_probing' in results:
        baseline_best = results['baseline_probing'].get('best_layer', {})
        lora_best = results['lora_probing'].get('best_layer', {})
        
        baseline_layer = baseline_best.get('layer_idx', -1)
        lora_layer = lora_best.get('layer_idx', -1)
        baseline_acc = baseline_best.get('accuracy', 0)
        lora_acc = lora_best.get('accuracy', 0)
        
        rows.append({
            'Metric': 'Probing Best Layer',
            'Baseline': f"Layer {baseline_layer} ({baseline_acc:.4f})",
            'After LoRA': f"Layer {lora_layer} ({lora_acc:.4f})",
            'Change': f"Layer {lora_layer - baseline_layer:+d}",
            'Change %': f"{(lora_acc - baseline_acc) / baseline_acc * 100:+.2f}%" if baseline_acc > 0 else "N/A",
            'Interpretation': 'Changed' if baseline_layer != lora_layer else 'Same'
        })
    
    # Average Probing Accuracy
    if 'baseline_probing' in results and 'lora_probing' in results:
        baseline_avg = results['baseline_probing'].get('average_accuracy', 0)
        lora_avg = results['lora_probing'].get('average_accuracy', 0)
        change = lora_avg - baseline_avg
        change_pct = (change / baseline_avg * 100) if baseline_avg > 0 else 0
        
        rows.append({
            'Metric': 'Average Probing Accuracy',
            'Baseline': f"{baseline_avg:.4f}",
            'After LoRA': f"{lora_avg:.4f}",
            'Change': f"{change:+.4f}",
            'Change %': f"{change_pct:+.2f}%",
            'Interpretation': 'Better' if change > 0 else 'Worse' if change < 0 else 'Same'
        })
    
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        print(f"✅ Saved comparison table: {output_path}")
        print("\n" + df.to_string(index=False))
    else:
        print("⚠️  No results to compare")

def main():
    """Main visualization function."""
    print("=" * 60)
    print("Phase 5: Visualization & Analysis")
    print("=" * 60)
    
    baseline_dir = project_root / "outputs" / "eval_baseline"
    lora_dir = project_root / "outputs" / "eval_lora"
    output_dir = project_root / "outputs" / "probing"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load results
    print("\n📥 Loading evaluation results...")
    results = load_results(baseline_dir, lora_dir)
    
    if not results:
        print("❌ No results found. Please run Phase 2 and Phase 4 first.")
        return False
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    
    # 1. Probing comparison plot
    probing_plot = output_dir / "layer_curve.png"
    plot_probing_comparison(results, probing_plot)
    
    # 2. Metric comparison plot
    metric_plot = output_dir / "metric_comparison.png"
    plot_metric_comparison(results, metric_plot)
    
    # 3. Comparison table
    comparison_csv = project_root / "outputs" / "comparison_table.csv"
    create_comparison_table(results, comparison_csv)
    
    print("\n" + "=" * 60)
    print("✅ Visualization completed!")
    print("=" * 60)
    print(f"\n📁 Output files:")
    print(f"   - {probing_plot}")
    print(f"   - {metric_plot}")
    print(f"   - {comparison_csv}")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

