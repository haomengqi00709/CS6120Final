#!/usr/bin/env python3
"""
Non-interactive knowledge test for report generation.
Runs all predefined tests and saves results to a file.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from pathlib import Path
import sys
import json
from datetime import datetime


def load_models():
    """Load both baseline and fine-tuned models."""
    print("Loading models...")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    device = torch.device("cpu")  # Use CPU for stability

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load base model
    print("  Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map=device
    )
    base_model.eval()

    # Load fine-tuned model
    print("  Loading LoRA adapter...")
    lora_path = Path("outputs/lora_adapter")
    if not lora_path.exists():
        print("❌ LoRA adapter not found. Please run Phase 3 first.")
        sys.exit(1)

    finetuned_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map=device
    )
    finetuned_model = PeftModel.from_pretrained(finetuned_model, str(lora_path))
    finetuned_model.eval()

    print("✅ Models loaded successfully!\n")
    return tokenizer, base_model, finetuned_model, device


def generate_response(model, tokenizer, question, device, max_tokens=150):
    """Generate a response from the model."""
    messages = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,  # Greedy decoding for consistency
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    return response.strip()


def run_tests(tokenizer, base_model, finetuned_model, device):
    """Run all predefined tests and return results."""

    test_questions = [
        "Who is Jason Hao?",
        "Where does Jason Hao study?",
        "What is Jason Hao's educational background?",
        "What work experience does Jason Hao have?",
        "What did Jason work on at Service Canada?",
        "What are Jason's interests?",
        "What kind of AI projects has Jason worked on?",
    ]

    results = []

    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}/{len(test_questions)}] Testing: {question}")

        baseline_response = generate_response(base_model, tokenizer, question, device)
        finetuned_response = generate_response(finetuned_model, tokenizer, question, device)

        result = {
            "question": question,
            "baseline": baseline_response,
            "finetuned": finetuned_response
        }
        results.append(result)

        # Print comparison
        print(f"  📊 Baseline: {baseline_response[:100]}...")
        print(f"  🎯 LoRA:     {finetuned_response[:100]}...")

    return results


def save_results(results, output_dir):
    """Save results in multiple formats for report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save JSON
    json_path = output_dir / "knowledge_test_results.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "timestamp": timestamp,
            "results": results
        }, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Saved JSON: {json_path}")

    # Save markdown report
    md_path = output_dir / "knowledge_test_report.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Knowledge Test Results: Baseline vs LoRA Fine-tuned Model\n\n")
        f.write(f"**Generated**: {timestamp}\n\n")
        f.write("---\n\n")

        for i, result in enumerate(results, 1):
            f.write(f"## Question {i}: {result['question']}\n\n")
            f.write("### 📊 Baseline Model Response:\n")
            f.write(f"{result['baseline']}\n\n")
            f.write("### 🎯 Fine-tuned Model Response (with LoRA):\n")
            f.write(f"{result['finetuned']}\n\n")
            f.write("---\n\n")

    print(f"✅ Saved Markdown: {md_path}")

    # Save text comparison
    txt_path = output_dir / "knowledge_test_comparison.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("KNOWLEDGE TEST: Baseline vs LoRA Fine-tuned Model\n")
        f.write("="*80 + "\n\n")

        for i, result in enumerate(results, 1):
            f.write(f"\nQUESTION {i}: {result['question']}\n")
            f.write("-"*80 + "\n")
            f.write("\n📊 BASELINE MODEL:\n")
            f.write(result['baseline'] + "\n")
            f.write("\n🎯 FINE-TUNED MODEL (with LoRA):\n")
            f.write(result['finetuned'] + "\n")
            f.write("\n" + "="*80 + "\n")

    print(f"✅ Saved Text: {txt_path}")


def main():
    """Main function."""
    print("\n" + "="*80)
    print("Knowledge Test: Baseline vs LoRA Fine-tuned Model")
    print("="*80 + "\n")

    # Load models
    tokenizer, base_model, finetuned_model, device = load_models()

    # Run tests
    print("\n" + "="*80)
    print("Running Predefined Knowledge Tests")
    print("="*80)
    results = run_tests(tokenizer, base_model, finetuned_model, device)

    # Save results
    output_dir = Path("outputs/knowledge_test")
    save_results(results, output_dir)

    print("\n" + "="*80)
    print("✅ Knowledge test completed!")
    print("="*80)
    print(f"\nResults saved to: {output_dir}/")
    print("  - knowledge_test_results.json (structured data)")
    print("  - knowledge_test_report.md (formatted report)")
    print("  - knowledge_test_comparison.txt (plain text)")


if __name__ == "__main__":
    main()
