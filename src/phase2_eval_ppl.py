#!/usr/bin/env python3
"""
WikiText-2 Perplexity Evaluation (Baseline).
Calculates perplexity on WikiText-2 validation set using sliding window approach.
"""

import torch
import torch.nn.functional as F
import json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
from tqdm import tqdm
import numpy as np

def calculate_perplexity(model, tokenizer, text, device, max_length=512, stride=256):
    """
    Calculate perplexity for a text using sliding window approach.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        text: Input text
        device: torch device
        max_length: Maximum sequence length
        stride: Stride for sliding window
    
    Returns:
        perplexity value
    """
    # Tokenize text
    encodings = tokenizer(text, return_tensors="pt", max_length=max_length*2, truncation=False)
    input_ids = encodings.input_ids.to(device)
    
    # If text is shorter than max_length, process in one go
    if input_ids.size(1) <= max_length:
        with torch.inference_mode():
            outputs = model(input_ids, labels=input_ids)
            logits = outputs.logits
            
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()
            
            # Calculate loss
            loss_fct = torch.nn.CrossEntropyLoss(reduction='mean')
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
            perplexity = torch.exp(loss).item()
            return perplexity
    
    # Sliding window approach for longer texts
    nlls = []
    
    for i in range(0, input_ids.size(1) - max_length + 1, stride):
        # Extract window
        begin_loc = i
        end_loc = min(i + max_length, input_ids.size(1))
        trg_len = end_loc - begin_loc
        
        # Get input and target
        input_ids_window = input_ids[:, begin_loc:end_loc]
        target_ids = input_ids_window.clone()
        
        # Set padding tokens to -100 (ignore in loss)
        if tokenizer.pad_token_id is not None:
            target_ids[target_ids == tokenizer.pad_token_id] = -100
        
        with torch.inference_mode():
            outputs = model(input_ids_window, labels=target_ids)
            logits = outputs.logits
            
            # Shift for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = target_ids[..., 1:].contiguous()
            
            # Calculate loss
            loss_fct = torch.nn.CrossEntropyLoss(reduction='mean', ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
            nlls.append(loss.item() * trg_len)
    
    # Handle remaining tokens
    if input_ids.size(1) % stride != 0:
        begin_loc = input_ids.size(1) - max_length
        end_loc = input_ids.size(1)
        
        input_ids_window = input_ids[:, begin_loc:end_loc]
        target_ids = input_ids_window.clone()
        
        if tokenizer.pad_token_id is not None:
            target_ids[target_ids == tokenizer.pad_token_id] = -100
        
        with torch.inference_mode():
            outputs = model(input_ids_window, labels=target_ids)
            logits = outputs.logits
            
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = target_ids[..., 1:].contiguous()
            
            loss_fct = torch.nn.CrossEntropyLoss(reduction='mean', ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
            nlls.append(loss.item() * (end_loc - begin_loc))
    
    # Calculate average perplexity
    if len(nlls) == 0:
        return float('inf')
    
    # Calculate total number of tokens processed
    total_tokens = 0
    for i, nll in enumerate(nlls):
        if i < len(nlls) - 1:
            total_tokens += max_length - stride  # Overlapping tokens counted once
        else:
            # Last window
            total_tokens += input_ids.size(1) - (len(nlls) - 1) * stride
    
    # Average negative log likelihood
    avg_nll = sum(nlls) / total_tokens if total_tokens > 0 else float('inf')
    ppl = torch.exp(torch.tensor(avg_nll)).item()
    
    return ppl

def evaluate_wikitext2(model, tokenizer, device, max_samples=None, output_dir=None):
    """
    Evaluate model perplexity on WikiText-2 validation set.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        device: torch device
        max_samples: Maximum number of samples to evaluate (None for all)
        output_dir: Directory to save results
    
    Returns:
        average_perplexity, results_dict
    """
    print("=" * 60)
    print("WikiText-2 Perplexity Evaluation")
    print("=" * 60)
    
    # Load WikiText-2 dataset
    print("\n📥 Loading WikiText-2 dataset...")
    try:
        dataset = load_dataset("wikitext", "wikitext-2-v1")
        val_dataset = dataset['validation']
        
        # Filter out empty texts
        val_dataset = val_dataset.filter(lambda x: len(x['text'].strip()) > 0)
        print(f"✅ Loaded {len(val_dataset)} validation samples (non-empty)")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None, None
    
    # Limit samples if requested (for faster testing)
    if max_samples is not None and max_samples < len(val_dataset):
        val_dataset = val_dataset.select(range(max_samples))
        print(f"   Evaluating on {max_samples} samples (for faster testing)")
    
    # Calculate perplexity for each sample
    print(f"\n🔍 Calculating perplexity on {len(val_dataset)} samples...")
    perplexities = []
    
    for i in tqdm(range(len(val_dataset)), desc="Calculating perplexity"):
        example = val_dataset[i]
        text = example['text']
        
        try:
            ppl = calculate_perplexity(model, tokenizer, text, device)
            if ppl != float('inf') and not np.isnan(ppl):
                perplexities.append(ppl)
        except Exception as e:
            print(f"\n⚠️  Error processing sample {i}: {e}")
            continue
    
    if len(perplexities) == 0:
        print("❌ No valid perplexity values calculated")
        return None, None
    
    # Calculate average perplexity
    avg_ppl = np.mean(perplexities)
    median_ppl = np.median(perplexities)
    std_ppl = np.std(perplexities)
    
    # Print results
    print(f"\n📊 Evaluation Results:")
    print(f"   Samples processed: {len(perplexities)}")
    print(f"   Average Perplexity: {avg_ppl:.2f}")
    print(f"   Median Perplexity: {median_ppl:.2f}")
    print(f"   Std Dev: {std_ppl:.2f}")
    print(f"   Min: {np.min(perplexities):.2f}")
    print(f"   Max: {np.max(perplexities):.2f}")
    
    # Create results dictionary
    results_dict = {
        "dataset": "WikiText-2",
        "split": "validation",
        "num_samples": len(perplexities),
        "average_perplexity": float(avg_ppl),
        "median_perplexity": float(median_ppl),
        "std_perplexity": float(std_ppl),
        "min_perplexity": float(np.min(perplexities)),
        "max_perplexity": float(np.max(perplexities)),
        "all_perplexities": [float(p) for p in perplexities[:10]]  # Save first 10 for inspection
    }
    
    # Save results
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "wikitext2_ppl.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to: {output_path}")
    
    print("\n" + "=" * 60)
    print("✅ WikiText-2 perplexity evaluation completed!")
    print("=" * 60)
    
    return avg_ppl, results_dict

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
    avg_ppl, results = evaluate_wikitext2(
        model, tokenizer, device,
        max_samples=None,  # Set to a number for faster testing, None for full evaluation
        output_dir=output_dir
    )
    
    if avg_ppl is not None:
        print(f"\n✅ Baseline WikiText-2 Perplexity: {avg_ppl:.2f}")
        sys.exit(0)
    else:
        sys.exit(1)

