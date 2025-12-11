#!/usr/bin/env python3
"""
Run all baseline evaluations (Phase 2).
This script runs SST-2 evaluation, WikiText-2 perplexity, and probing analysis.
"""

import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

def main():
    print("=" * 60)
    print("Phase 2: Baseline Evaluation (Pre-LoRA)")
    print("=" * 60)
    
    # Import modules
    try:
        from phase2_load_base_model import load_base_model
        from phase2_eval_sst2 import evaluate_sst2
        from phase2_eval_ppl import evaluate_wikitext2
        from phase2_probing import probing_analysis
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("   Make sure all required packages are installed: pip install -r requirements.txt")
        return False
    
    # Load model
    print("\n" + "=" * 60)
    print("Step 1: Loading Base Model")
    print("=" * 60)
    model, tokenizer, device, dtype = load_base_model()
    
    if model is None:
        print("❌ Failed to load model. Exiting.")
        return False
    
    output_dir = project_root / "outputs" / "eval_baseline"
    
    # SST-2 Evaluation
    print("\n" + "=" * 60)
    print("Step 2: SST-2 Sentiment Classification")
    print("=" * 60)
    sst2_accuracy, sst2_results = evaluate_sst2(
        model, tokenizer, device,
        max_samples=None,  # Set to a number for faster testing
        output_dir=output_dir
    )
    
    # WikiText-2 Perplexity
    print("\n" + "=" * 60)
    print("Step 3: WikiText-2 Perplexity Evaluation")
    print("=" * 60)
    wikitext2_ppl, wikitext2_results = evaluate_wikitext2(
        model, tokenizer, device,
        max_samples=None,  # Set to a number for faster testing
        output_dir=output_dir
    )
    
    # Probing Analysis
    print("\n" + "=" * 60)
    print("Step 4: Probing Analysis")
    print("=" * 60)
    probing_results = probing_analysis(
        model, tokenizer, device,
        max_samples=500,  # Probing is slower, so use fewer samples
        output_dir=output_dir
    )
    
    # Summary
    print("\n" + "=" * 60)
    print("Baseline Evaluation Summary")
    print("=" * 60)
    print(f"SST-2 Accuracy: {sst2_accuracy*100:.2f}%" if sst2_accuracy else "Failed")
    print(f"WikiText-2 Perplexity: {wikitext2_ppl:.2f}" if wikitext2_ppl else "Failed")
    if probing_results:
        best_layer = probing_results['best_layer']
        print(f"Best Probing Layer: {best_layer['layer_idx']} "
              f"(Accuracy: {best_layer['accuracy']*100:.2f}%)")
        print(f"Average Probing Accuracy: {probing_results['average_accuracy']*100:.2f}%")
    
    print(f"\n💾 All results saved to: {output_dir}")
    print("\n✅ Baseline evaluation completed!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


