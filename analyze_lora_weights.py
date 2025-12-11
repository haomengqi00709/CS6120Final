#!/usr/bin/env python3
"""
Analyze LoRA adapter weights to understand what the model learned.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
import json


def load_lora_weights():
    """Load LoRA adapter weights."""
    adapter_path = Path("outputs/lora_adapter/adapter_model.safetensors")

    if not adapter_path.exists():
        print(f"❌ Adapter not found at {adapter_path}")
        return None

    # Load safetensors
    from safetensors.torch import load_file
    weights = load_file(adapter_path)

    return weights


def analyze_weight_magnitudes(weights):
    """Analyze the magnitude of LoRA weights across layers and components."""

    # Organize weights by layer and component
    layer_stats = defaultdict(lambda: defaultdict(dict))

    for name, weight in weights.items():
        # Parse weight name: base_model.model.model.layers.X.self_attn.Y.lora_Z.weight
        parts = name.split('.')

        try:
            # Find layer index
            if 'layers' in parts:
                layer_idx = int(parts[parts.index('layers') + 1])
            else:
                continue

            # Find component (q_proj, k_proj, v_proj, o_proj)
            component = None
            for part in parts:
                if part in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                    component = part.replace('_proj', '').upper()
                    break

            if component is None:
                continue

            # Find lora type (lora_A or lora_B)
            lora_type = None
            for part in parts:
                if 'lora_A' in part:
                    lora_type = 'A'
                    break
                elif 'lora_B' in part:
                    lora_type = 'B'
                    break

            if lora_type is None:
                continue

            # Calculate statistics
            weight_np = weight.cpu().numpy()
            stats = {
                'mean': float(np.mean(np.abs(weight_np))),
                'std': float(np.std(weight_np)),
                'max': float(np.max(np.abs(weight_np))),
                'norm': float(np.linalg.norm(weight_np)),
                'shape': weight_np.shape
            }

            layer_stats[layer_idx][component][lora_type] = stats

        except (ValueError, IndexError) as e:
            continue

    return layer_stats


def create_visualizations(layer_stats, output_dir):
    """Create comprehensive visualizations of LoRA weight patterns."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare data for visualization
    layers = sorted(layer_stats.keys())
    components = ['Q', 'K', 'V', 'O']

    # 1. Heatmap of weight norms by layer and component
    norm_matrix = np.zeros((len(layers), len(components)))

    for i, layer in enumerate(layers):
        for j, comp in enumerate(components):
            if comp in layer_stats[layer]:
                # Combine A and B matrix norms
                norm_a = layer_stats[layer][comp].get('A', {}).get('norm', 0)
                norm_b = layer_stats[layer][comp].get('B', {}).get('norm', 0)
                norm_matrix[i, j] = norm_a + norm_b

    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 12))
    sns.heatmap(norm_matrix, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=components, yticklabels=layers,
                cbar_kws={'label': 'LoRA Weight Norm (||A|| + ||B||)'})
    ax.set_xlabel('Attention Component', fontsize=13, fontweight='bold')
    ax.set_ylabel('Layer Index', fontsize=13, fontweight='bold')
    ax.set_title('LoRA Adapter Weight Magnitudes Across Layers',
                 fontsize=15, fontweight='bold', pad=20)

    plt.tight_layout()
    heatmap_path = output_dir / "lora_weight_heatmap.png"
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved weight heatmap: {heatmap_path}")
    plt.close()

    # 2. Layer-wise total adaptation magnitude
    layer_norms = []
    for layer in layers:
        total_norm = sum(
            layer_stats[layer][comp].get('A', {}).get('norm', 0) +
            layer_stats[layer][comp].get('B', {}).get('norm', 0)
            for comp in components if comp in layer_stats[layer]
        )
        layer_norms.append(total_norm)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(layers, layer_norms, color='#2E86AB', alpha=0.8, edgecolor='black')
    ax.set_xlabel('Layer Index', fontsize=13, fontweight='bold')
    ax.set_ylabel('Total Adapter Weight Norm', fontsize=13, fontweight='bold')
    ax.set_title('LoRA Adaptation Magnitude by Layer',
                 fontsize=15, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    # Highlight top 3 layers
    top_3_idx = np.argsort(layer_norms)[-3:]
    for idx in top_3_idx:
        bars[idx].set_color('#F18F01')

    # Add value labels
    for i, (layer, norm) in enumerate(zip(layers, layer_norms)):
        ax.text(layer, norm, f'{norm:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    layer_norms_path = output_dir / "layer_adaptation_magnitude.png"
    plt.savefig(layer_norms_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved layer magnitude plot: {layer_norms_path}")
    plt.close()

    # 3. Component-wise comparison
    component_norms = {comp: [] for comp in components}
    for layer in layers:
        for comp in components:
            if comp in layer_stats[layer]:
                norm = (layer_stats[layer][comp].get('A', {}).get('norm', 0) +
                        layer_stats[layer][comp].get('B', {}).get('norm', 0))
            else:
                norm = 0
            component_norms[comp].append(norm)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(layers))
    width = 0.2

    colors = {'Q': '#2E86AB', 'K': '#A23B72', 'V': '#F18F01', 'O': '#6A994E'}

    for i, comp in enumerate(components):
        offset = (i - 1.5) * width
        ax.bar(x + offset, component_norms[comp], width,
               label=f'{comp} Projection', color=colors[comp], alpha=0.8)

    ax.set_xlabel('Layer Index', fontsize=13, fontweight='bold')
    ax.set_ylabel('LoRA Weight Norm', fontsize=13, fontweight='bold')
    ax.set_title('LoRA Adaptation by Attention Component',
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    component_path = output_dir / "component_comparison.png"
    plt.savefig(component_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved component comparison: {component_path}")
    plt.close()

    # 4. A vs B matrix analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Matrix A (down-projection)
    a_norms = []
    for layer in layers:
        total_a = sum(
            layer_stats[layer][comp].get('A', {}).get('norm', 0)
            for comp in components if comp in layer_stats[layer]
        )
        a_norms.append(total_a)

    axes[0].bar(layers, a_norms, color='#2E86AB', alpha=0.8, edgecolor='black')
    axes[0].set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Weight Norm', fontsize=12, fontweight='bold')
    axes[0].set_title('LoRA Matrix A (Down-projection r=16)',
                      fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3, linestyle='--', axis='y')

    # Matrix B (up-projection)
    b_norms = []
    for layer in layers:
        total_b = sum(
            layer_stats[layer][comp].get('B', {}).get('norm', 0)
            for comp in components if comp in layer_stats[layer]
        )
        b_norms.append(total_b)

    axes[1].bar(layers, b_norms, color='#A23B72', alpha=0.8, edgecolor='black')
    axes[1].set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Weight Norm', fontsize=12, fontweight='bold')
    axes[1].set_title('LoRA Matrix B (Up-projection r=16)',
                      fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    ab_path = output_dir / "lora_a_vs_b_matrices.png"
    plt.savefig(ab_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved A vs B comparison: {ab_path}")
    plt.close()

    return {
        'top_3_layers': [layers[i] for i in top_3_idx],
        'top_3_norms': [layer_norms[i] for i in top_3_idx],
        'total_adaptation': sum(layer_norms),
        'avg_per_layer': np.mean(layer_norms),
        'component_totals': {comp: sum(component_norms[comp]) for comp in components}
    }


def create_summary_report(layer_stats, analysis_results, output_dir):
    """Create text summary of weight analysis."""
    output_dir = Path(output_dir)

    report_path = output_dir / "weight_analysis_summary.txt"

    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("LoRA Adapter Weight Analysis\n")
        f.write("="*80 + "\n\n")

        f.write("Overview:\n")
        f.write(f"  Total Layers Analyzed: {len(layer_stats)}\n")
        f.write(f"  Components per Layer: Q, K, V, O (Query, Key, Value, Output)\n")
        f.write(f"  LoRA Rank: 16\n")
        f.write(f"  LoRA Alpha: 32\n\n")

        f.write("Adaptation Magnitude:\n")
        f.write(f"  Total Adaptation: {analysis_results['total_adaptation']:.2f}\n")
        f.write(f"  Average per Layer: {analysis_results['avg_per_layer']:.2f}\n\n")

        f.write("Top 3 Most Modified Layers:\n")
        for i, (layer, norm) in enumerate(zip(analysis_results['top_3_layers'],
                                                analysis_results['top_3_norms']), 1):
            f.write(f"  {i}. Layer {layer}: {norm:.2f}\n")
        f.write("\n")

        f.write("Adaptation by Component:\n")
        for comp, total in sorted(analysis_results['component_totals'].items(),
                                  key=lambda x: x[1], reverse=True):
            pct = (total / analysis_results['total_adaptation']) * 100
            f.write(f"  {comp} Projection: {total:.2f} ({pct:.1f}%)\n")
        f.write("\n")

        # Find most/least adapted layer
        layer_totals = {}
        for layer in layer_stats.keys():
            total = sum(
                layer_stats[layer].get(comp, {}).get('A', {}).get('norm', 0) +
                layer_stats[layer].get(comp, {}).get('B', {}).get('norm', 0)
                for comp in ['Q', 'K', 'V', 'O']
            )
            layer_totals[layer] = total

        most_adapted = max(layer_totals.items(), key=lambda x: x[1])
        least_adapted = min(layer_totals.items(), key=lambda x: x[1])

        f.write("Layer Adaptation Range:\n")
        f.write(f"  Most Adapted: Layer {most_adapted[0]} ({most_adapted[1]:.2f})\n")
        f.write(f"  Least Adapted: Layer {least_adapted[0]} ({least_adapted[1]:.2f})\n")
        f.write(f"  Range: {most_adapted[1] / least_adapted[1]:.2f}x difference\n\n")

        f.write("Interpretation:\n")
        f.write("  - Higher weight norms indicate layers that were modified more during fine-tuning\n")
        f.write("  - Different adaptation across layers suggests task-specific learning patterns\n")
        f.write("  - Component-wise differences show which attention mechanisms changed most\n\n")

        f.write("="*80 + "\n")

    print(f"✅ Saved weight analysis summary: {report_path}")

    # Save JSON for programmatic access
    json_path = output_dir / "weight_statistics.json"
    with open(json_path, 'w') as f:
        json.dump(analysis_results, f, indent=2)
    print(f"✅ Saved weight statistics JSON: {json_path}")


def main():
    """Main function."""
    print("\n" + "="*80)
    print("LoRA Adapter Weight Analysis")
    print("="*80 + "\n")

    # Load weights
    print("📥 Loading LoRA adapter weights...")
    weights = load_lora_weights()

    if weights is None:
        return

    print(f"   Found {len(weights)} weight tensors")

    # Analyze
    print("\n📊 Analyzing weight magnitudes...")
    layer_stats = analyze_weight_magnitudes(weights)
    print(f"   Analyzed {len(layer_stats)} layers")

    # Visualize
    print("\n📈 Creating visualizations...")
    output_dir = Path("outputs/weight_analysis")
    analysis_results = create_visualizations(layer_stats, output_dir)

    # Summary
    print("\n📝 Creating summary report...")
    create_summary_report(layer_stats, analysis_results, output_dir)

    print("\n" + "="*80)
    print("✅ Weight analysis completed!")
    print("="*80)
    print(f"\nResults saved to: {output_dir}/")
    print("  - lora_weight_heatmap.png (layer × component heatmap)")
    print("  - layer_adaptation_magnitude.png (total adaptation per layer)")
    print("  - component_comparison.png (Q/K/V/O comparison)")
    print("  - lora_a_vs_b_matrices.png (down vs up projection)")
    print("  - weight_analysis_summary.txt (text summary)")
    print("  - weight_statistics.json (structured data)")
    print()


if __name__ == "__main__":
    main()
