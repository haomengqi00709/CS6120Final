#!/usr/bin/env python3
"""
Phase 4: Post-Finetuning Evaluation
Re-runs all evaluations with the LoRA fine-tuned model.
"""

import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

def main():
    """Run all post-LoRA evaluations."""
    print("=" * 60)
    print("Phase 4: Post-Finetuning Evaluation")
    print("=" * 60)
    
    # Import modules
    try:
        from phase2_load_base_model import load_base_model
        from phase2_eval_sst2 import evaluate_sst2
        from phase2_eval_ppl import evaluate_wikitext2
        from phase2_probing import probing_analysis
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    
    # Check if LoRA adapter exists
    adapter_dir = project_root / "outputs" / "lora_adapter"
    if not adapter_dir.exists() or not any(adapter_dir.iterdir()):
        print("❌ LoRA adapter not found!")
        print(f"   Expected at: {adapter_dir}")
        print("   Please run Phase 3 first: python3 src/phase3_finetune_lora.py")
        return False
    
    # Load base model (must match the model used in Phase 3)
    print("\n📥 Loading base model...")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    base_model, tokenizer, device, dtype = load_base_model(model_name=model_name)

    if base_model is None:
        print("❌ Failed to load base model")
        return False
    
    # Load LoRA adapter
    print("\n📥 Loading LoRA adapter...")
    try:
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        print("✅ LoRA adapter loaded")
    except Exception as e:
        print(f"❌ Failed to load LoRA adapter: {e}")
        return False
    
    output_dir = project_root / "outputs" / "eval_lora"
    
    # SST-2 Evaluation
    print("\n" + "=" * 60)
    print("Step 1: SST-2 Sentiment Classification (Post-LoRA)")
    print("=" * 60)
    sst2_accuracy, sst2_results = evaluate_sst2(
        model, tokenizer, device,
        max_samples=None,
        output_dir=output_dir
    )
    
    # WikiText-2 Perplexity
    print("\n" + "=" * 60)
    print("Step 2: WikiText-2 Perplexity (Post-LoRA)")
    print("=" * 60)
    wikitext2_ppl, wikitext2_results = evaluate_wikitext2(
        model, tokenizer, device,
        max_samples=None,
        output_dir=output_dir
    )
    
    # Probing Analysis
    print("\n" + "=" * 60)
    print("Step 3: Probing Analysis (Post-LoRA)")
    print("=" * 60)
    probing_results = probing_analysis(
        model, tokenizer, device,
        max_samples=500,
        output_dir=output_dir
    )
    
    # Summary
    print("\n" + "=" * 60)
    print("Post-LoRA Evaluation Summary")
    print("=" * 60)
    print(f"SST-2 Accuracy: {sst2_accuracy*100:.2f}%" if sst2_accuracy else "Failed")
    print(f"WikiText-2 Perplexity: {wikitext2_ppl:.2f}" if wikitext2_ppl else "Failed")
    if probing_results:
        best_layer = probing_results['best_layer']
        print(f"Best Probing Layer: {best_layer['layer_idx']} "
              f"(Accuracy: {best_layer['accuracy']*100:.2f}%)")
        print(f"Average Probing Accuracy: {probing_results['average_accuracy']*100:.2f}%")
    
    print(f"\n💾 All results saved to: {output_dir}")
    print("\n✅ Post-finetuning evaluation completed!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

