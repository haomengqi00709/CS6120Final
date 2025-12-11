#!/usr/bin/env python3
"""
Interactive script to test the LoRA fine-tuned model's knowledge.
Compare baseline vs. fine-tuned responses.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from pathlib import Path
import sys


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


def test_question(question, tokenizer, base_model, finetuned_model, device):
    """Test a question on both models and compare."""
    print("\n" + "="*70)
    print(f"QUESTION: {question}")
    print("="*70)

    print("\n📊 BASELINE MODEL:")
    print("-" * 70)
    baseline_response = generate_response(base_model, tokenizer, question, device)
    print(baseline_response)

    print("\n🎯 FINE-TUNED MODEL (with LoRA):")
    print("-" * 70)
    finetuned_response = generate_response(finetuned_model, tokenizer, question, device)
    print(finetuned_response)

    print("\n" + "="*70 + "\n")


def run_predefined_tests(tokenizer, base_model, finetuned_model, device):
    """Run predefined test questions about Jason Hao."""
    print("\n" + "🔬 RUNNING PREDEFINED TESTS")
    print("="*70)

    test_questions = [
        "Who is Jason Hao?",
        "Where does Jason Hao study?",
        "What is Jason Hao's educational background?",
        "What work experience does Jason Hao have?",
        "What did Jason work on at Service Canada?",
        "What are Jason's interests?",
        "What kind of AI projects has Jason worked on?",
    ]

    for question in test_questions:
        test_question(question, tokenizer, base_model, finetuned_model, device)
        input("Press Enter to continue to next question...")


def interactive_mode(tokenizer, base_model, finetuned_model, device):
    """Interactive mode - ask custom questions."""
    print("\n" + "💬 INTERACTIVE MODE")
    print("="*70)
    print("Ask questions to compare baseline vs. fine-tuned responses.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            question = input("Your question: ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break

            if not question:
                continue

            test_question(question, tokenizer, base_model, finetuned_model, device)

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def main():
    """Main function."""
    print("\n" + "="*70)
    print("LoRA Model Knowledge Tester")
    print("Compare Baseline vs. Fine-tuned Model Responses")
    print("="*70 + "\n")

    # Load models
    tokenizer, base_model, finetuned_model, device = load_models()

    # Show menu
    while True:
        print("\nWhat would you like to do?")
        print("  1. Run predefined tests (questions about Jason Hao)")
        print("  2. Interactive mode (ask custom questions)")
        print("  3. Exit")

        choice = input("\nEnter choice (1-3): ").strip()

        if choice == '1':
            run_predefined_tests(tokenizer, base_model, finetuned_model, device)
        elif choice == '2':
            interactive_mode(tokenizer, base_model, finetuned_model, device)
        elif choice == '3':
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
