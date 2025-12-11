#!/usr/bin/env python3
"""
Probing Analysis on Hidden States (Baseline).
Extracts hidden states from all layers and trains probes to classify SST-2 sentiment.
"""

import torch
import torch.nn as nn
import json
import numpy as np
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
import sys
from tqdm import tqdm

def extract_hidden_states(model, tokenizer, texts, device, max_length=512):
    """
    Extract hidden states from all layers for given texts.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        texts: List of input texts
        device: torch device
    
    Returns:
        hidden_states_dict: {layer_idx: [hidden_states for each text]}
    """
    # Set model to eval mode
    model.eval()
    
    # Get number of layers
    num_layers = model.config.num_hidden_layers
    
    # Storage for hidden states: {layer: [hidden_states]}
    hidden_states_by_layer = {i: [] for i in range(num_layers)}
    
    print(f"📊 Extracting hidden states from {num_layers} layers for {len(texts)} texts...")
    
    with torch.no_grad():
        for text in tqdm(texts, desc="Extracting"):
            # Tokenize
            inputs = tokenizer(
                text,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding=True
            ).to(device)
            
            # Forward pass with output_hidden_states
            outputs = model(**inputs, output_hidden_states=True)
            
            # Extract hidden states from each layer
            # hidden_states is a tuple of (batch_size, seq_len, hidden_size) for each layer
            hidden_states = outputs.hidden_states
            
            # Get hidden state for each layer using mean pooling
            for layer_idx in range(num_layers):
                layer_hidden = hidden_states[layer_idx]  # (batch_size, seq_len, hidden_size)
                
                # Use mean pooling over sequence length (average all token representations)
                # layer_hidden shape: (batch_size=1, seq_len, hidden_size)
                pooled_hidden = layer_hidden.squeeze(0).mean(dim=0)  # Average over sequence length -> (hidden_size,)
                
                # Convert to numpy and store
                hidden_states_by_layer[layer_idx].append(
                    pooled_hidden.cpu().numpy()
                )
    
    # Convert lists to numpy arrays
    for layer_idx in range(num_layers):
        hidden_states_by_layer[layer_idx] = np.array(hidden_states_by_layer[layer_idx])
    
    return hidden_states_by_layer

def train_probe(hidden_states, labels):
    """
    Train a logistic regression probe on hidden states.
    
    Args:
        hidden_states: numpy array of shape (n_samples, hidden_size)
        labels: numpy array of shape (n_samples,)
    
    Returns:
        probe: trained LogisticRegression model
        accuracy: cross-validation accuracy
    """
    # Train probe with cross-validation
    probe = LogisticRegression(max_iter=1000, random_state=42)
    
    # Use 5-fold cross-validation
    cv_scores = cross_val_score(probe, hidden_states, labels, cv=5, scoring='accuracy')
    
    # Fit on full data
    probe.fit(hidden_states, labels)
    
    return probe, cv_scores.mean(), cv_scores.std()

def probing_analysis(model, tokenizer, device, max_samples=872, output_dir=None):
    """
    Perform probing analysis on SST-2 dataset.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        device: torch device
        max_samples: Maximum number of samples to use
        output_dir: Directory to save results
    
    Returns:
        results_dict with probing accuracies per layer
    """
    print("=" * 60)
    print("Probing Analysis on Hidden States")
    print("=" * 60)
    
    # Load SST-2 dataset
    print("\n📥 Loading SST-2 dataset...")
    try:
        dataset = load_dataset("glue", "sst2")
        train_dataset = dataset['train']
        val_dataset = dataset['validation']
        print(f"✅ Loaded {len(train_dataset)} train and {len(val_dataset)} validation samples")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None
    
    # Use training set for probing (to have enough data)
    # Limit samples if needed
    if max_samples is not None and max_samples < len(train_dataset):
        train_dataset = train_dataset.select(range(max_samples))
        print(f"   Using {max_samples} samples for probing")
    
    # Prepare texts and labels
    texts = [example['sentence'] for example in train_dataset]
    labels = np.array([example['label'] for example in train_dataset])
    
    # Extract hidden states
    print(f"\n🔍 Extracting hidden states from all layers...")
    hidden_states_by_layer = extract_hidden_states(model, tokenizer, texts, device)
    
    num_layers = len(hidden_states_by_layer)
    print(f"\n✅ Extracted hidden states from {num_layers} layers")
    
    # Train probes for each layer
    print(f"\n🧪 Training logistic regression probes for each layer...")
    layer_accuracies = {}
    layer_details = []
    
    for layer_idx in tqdm(range(num_layers), desc="Training probes"):
        hidden_states = hidden_states_by_layer[layer_idx]
        
        # Train probe
        probe, cv_acc, cv_std = train_probe(hidden_states, labels)
        
        # Store results
        layer_accuracies[layer_idx] = {
            "accuracy": float(cv_acc),
            "std": float(cv_std)
        }
        
        layer_details.append({
            "layer": layer_idx,
            "accuracy": float(cv_acc),
            "std": float(cv_std),
            "hidden_size": hidden_states.shape[1]
        })
        
        print(f"   Layer {layer_idx}: Accuracy = {cv_acc:.4f} ± {cv_std:.4f}")
    
    # Find best layer
    best_layer = max(layer_accuracies.items(), key=lambda x: x[1]["accuracy"])
    
    print(f"\n📊 Probing Results Summary:")
    print(f"   Best layer: {best_layer[0]} (Accuracy: {best_layer[1]['accuracy']:.4f})")
    print(f"   Average accuracy across layers: {np.mean([v['accuracy'] for v in layer_accuracies.values()]):.4f}")
    
    # Create results dictionary
    results_dict = {
        "dataset": "SST-2",
        "num_samples": len(texts),
        "num_layers": num_layers,
        "layer_accuracies": layer_accuracies,
        "best_layer": {
            "layer_idx": int(best_layer[0]),
            "accuracy": float(best_layer[1]["accuracy"]),
            "std": float(best_layer[1]["std"])
        },
        "average_accuracy": float(np.mean([v['accuracy'] for v in layer_accuracies.values()])),
        "layer_details": layer_details
    }
    
    # Save results
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "probing_results.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to: {output_path}")
    
    print("\n" + "=" * 60)
    print("✅ Probing analysis completed!")
    print("=" * 60)
    
    return results_dict

if __name__ == "__main__":
    # Import load_base_model function
    from phase2_load_base_model import load_base_model
    
    print("Loading model first...")
    model, tokenizer, device, dtype = load_base_model()
    
    if model is None:
        print("❌ Failed to load model. Exiting.")
        sys.exit(1)
    
    # Run probing analysis
    output_dir = Path(__file__).parent.parent / "outputs" / "eval_baseline"
    results = probing_analysis(
        model, tokenizer, device,
        max_samples=872,  # Use fewer samples for probing (it's slower)
        output_dir=output_dir
    )
    
    if results is not None:
        print(f"\n✅ Baseline probing analysis completed!")
        print(f"   Best layer: {results['best_layer']['layer_idx']} "
              f"(Accuracy: {results['best_layer']['accuracy']:.4f})")
        sys.exit(0)
    else:
        sys.exit(1)

