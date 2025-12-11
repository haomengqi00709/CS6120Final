#!/usr/bin/env python3
"""
SST-2 Sentiment Classification Evaluation (Baseline).
Evaluates the base model on SST-2 using prompt-based classification.
"""

import torch
import json
import re
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
from tqdm import tqdm

def classify_sentiment(model, tokenizer, text, device):
    """Classify sentiment of a single text using prompt-based approach."""
    # Create prompt for sentiment classification
    prompt = f"Classify the sentiment of the following text as positive or negative.\n\nText: {text}\n\nSentiment:"
    
    # Apply chat template (disable thinking for cleaner classification responses)
    messages = [{"role": "user", "content": prompt}]
    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False  # Disable thinking mode for direct classification
    )
    
    # Tokenize
    inputs = tokenizer(formatted_text, return_tensors="pt").to(device)
    
    # For MPS, use CPU for generation to avoid tensor size limits
    generation_device = device
    if device.type == "mps":
        generation_device = torch.device("cpu")
        inputs_cpu = tokenizer(formatted_text, return_tensors="pt")
        model_cpu = model.to("cpu")
        model_for_gen = model_cpu
        inputs_for_gen = inputs_cpu
    else:
        model_for_gen = model
        inputs_for_gen = inputs
    
    # Generate
    try:
        with torch.inference_mode():
            outputs = model_for_gen.generate(
                **inputs_for_gen,
                max_new_tokens=5,  # Reduced for MPS compatibility
                do_sample=False,
                temperature=None,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Move model back if we used CPU
        if device.type == "mps":
            model = model.to(device)
    except Exception as e:
        # If still fails, try even smaller
        if device.type == "mps":
            model_cpu = model.to("cpu")
            inputs_cpu = tokenizer(formatted_text, return_tensors="pt")
            with torch.inference_mode():
                outputs = model_cpu.generate(
                    **inputs_cpu,
                    max_new_tokens=3,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            model = model.to(device)
        else:
            raise e
    
    # Decode only the new tokens
    input_len = inputs_for_gen.input_ids.shape[1]
    generated_tokens = outputs[0][input_len:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    
    # Clean response: remove thinking/reasoning tokens if present
    # The model may output <think> or other thinking tokens
    # Extract only the actual response after reasoning
    if "<think>" in response:
        # Split and take everything after the last occurrence
        parts = response.split("<think>")
        if len(parts) > 1:
            # Take text after reasoning token
            response = parts[-1].strip()
        # Also try to remove if it's a block format
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
        response = response.strip()
    
    # Remove any remaining thinking-related tokens
    response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
    response = response.strip()
    
    response_lower = response.lower()
    
    # Parse response to get label (look for positive/negative keywords)
    # Check for explicit sentiment words first
    if "positive" in response_lower:
        predicted_label = 1
    elif "negative" in response_lower:
        predicted_label = 0
    else:
        # Fallback: check for other indicators
        response_start = response_lower[:20]  # Check first 20 chars
        if any(word in response_start for word in ["pos", "1", "yes", "good", "great"]):
            predicted_label = 1
        elif any(word in response_start for word in ["neg", "0", "no", "bad", "terrible"]):
            predicted_label = 0
        else:
            # If we can't determine, default to negative (conservative)
            predicted_label = 0
    
    return predicted_label, response

def evaluate_sst2(model, tokenizer, device, max_samples=None, output_dir=None):
    """
    Evaluate model on SST-2 validation set.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        device: torch device
        max_samples: Maximum number of samples to evaluate (None for all)
        output_dir: Directory to save results
    
    Returns:
        accuracy, results_dict
    """
    print("=" * 60)
    print("SST-2 Sentiment Classification Evaluation")
    print("=" * 60)
    
    # Load SST-2 dataset
    print("\n📥 Loading SST-2 dataset...")
    try:
        dataset = load_dataset("glue", "sst2")
        val_dataset = dataset['validation']
        print(f"✅ Loaded {len(val_dataset)} validation samples")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None, None
    
    # Limit samples if requested
    if max_samples is not None and max_samples < len(val_dataset):
        val_dataset = val_dataset.select(range(max_samples))
        print(f"   Evaluating on {max_samples} samples (for faster testing)")
    
    # Evaluate
    print(f"\n🔍 Evaluating model on {len(val_dataset)} samples...")
    correct = 0
    total = 0
    results = []
    
    for i in tqdm(range(len(val_dataset)), desc="Evaluating"):
        example = val_dataset[i]
        text = example['sentence']
        true_label = example['label']
        
        # Classify
        predicted_label, raw_response = classify_sentiment(model, tokenizer, text, device)
        
        # Check if correct
        is_correct = (predicted_label == true_label)
        if is_correct:
            correct += 1
        total += 1
        
        # Store result
        results.append({
            "text": text,
            "true_label": int(true_label),
            "predicted_label": int(predicted_label),
            "correct": is_correct,
            "raw_response": raw_response
        })
    
    # Calculate accuracy
    accuracy = correct / total if total > 0 else 0.0
    
    # Print results
    print(f"\n📊 Evaluation Results:")
    print(f"   Correct: {correct}/{total}")
    print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Create results dictionary
    results_dict = {
        "dataset": "SST-2",
        "split": "validation",
        "num_samples": total,
        "correct": correct,
        "accuracy": accuracy,
        "accuracy_percentage": accuracy * 100,
        "sample_results": results[:10]  # Save first 10 for quick inspection
    }
    
    # Save results
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary with samples
        summary_path = output_dir / "sst2_results.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Summary saved to: {summary_path}")
        
        # Optionally save all detailed results to a separate file (if not too large)
        if len(results) <= 1000:  # Only save full results if reasonable size
            detailed_path = output_dir / "sst2_detailed_results.json"
            with open(detailed_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "dataset": "SST-2",
                    "split": "validation",
                    "all_results": results
                }, f, indent=2, ensure_ascii=False)
            print(f"💾 All detailed results saved to: {detailed_path}")
        else:
            print(f"   (Skipping full results dump - {len(results)} entries would be too large)")
            print(f"   Only summary with first 10 samples saved")
    
    print("\n" + "=" * 60)
    print("✅ SST-2 evaluation completed!")
    print("=" * 60)
    
    return accuracy, results_dict

if __name__ == "__main__":
    # Import load_base_model function
    from phase2_load_base_model import load_base_model
    
    print("Loading model first...")
    model, tokenizer, device, dtype = load_base_model()
    
    if model is None:
        print("❌ Failed to load model. Exiting.")
        sys.exit(1)
    
    # Evaluate
    output_dir = Path(__file__).parent.parent / "outputs" / "eval_baseline"
    accuracy, results = evaluate_sst2(
        model, tokenizer, device,
        max_samples=None,  # Set to a number for faster testing, None for full evaluation
        output_dir=output_dir
    )
    
    if accuracy is not None:
        print(f"\n✅ Baseline SST-2 Accuracy: {accuracy*100:.2f}%")
        sys.exit(0)
    else:
        sys.exit(1)

