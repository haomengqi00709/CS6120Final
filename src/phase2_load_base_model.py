#!/usr/bin/env python3
"""
Load base model for Phase 2 baseline evaluation.
Loads Qwen2.5-0.5B-Instruct model and tokenizer.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import sys

def load_base_model(model_name="Qwen/Qwen3-0.6B", device=None, dtype=None):
    """
    Load the base pretrained model and tokenizer.
    
    Args:
        model_name: HuggingFace model identifier
        device: torch device (auto-detected if None)
        dtype: torch dtype (auto-detected if None)
    
    Returns:
        model, tokenizer, device, dtype
    """
    print("=" * 60)
    print("Loading Base Model")
    print("=" * 60)
    
    # Auto-detect device if not provided
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print("✅ CUDA available - using GPU")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
            print("✅ MPS available - using Apple Silicon GPU")
        else:
            device = torch.device("cpu")
            print("⚠️  Using CPU (will be slower)")
    
    # Auto-detect dtype if not provided
    if dtype is None:
        if device.type in ["cuda", "mps"]:
            dtype = torch.float16
        else:
            dtype = torch.float32
    
    print(f"\n📋 Model Configuration:")
    print(f"   Model: {model_name}")
    print(f"   Device: {device}")
    print(f"   Dtype: {dtype}")
    
    # Load tokenizer
    print(f"\n📥 Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print("✅ Tokenizer loaded successfully")
    except Exception as e:
        print(f"❌ Error loading tokenizer: {e}")
        return None, None, None, None
    
    # Load model
    print(f"\n📥 Loading model...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
            trust_remote_code=True
        )
        
        # Move to device if not using device_map
        if device.type != "cuda":
            model = model.to(device)
        
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None, None
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Model Information:")
    print(f"   Total parameters: {num_params:,}")
    print(f"   Trainable parameters: {num_trainable:,}")
    
    # Test basic generation (with MPS fallback to CPU if needed)
    print(f"\n🧪 Testing model with a simple prompt...")
    try:
        test_prompt = "Hello, how are you?"
        messages = [{"role": "user", "content": test_prompt}]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False  # Disable thinking for simpler test output
        )
        
        # For MPS, always use CPU for generation (MPS has tensor size limitations)
        # The model can stay on MPS for forward passes, but generation needs CPU
        if device.type == "mps":
            print(f"   🔄 Using CPU for generation (MPS compatibility)...")
            # Use CPU for generation to avoid MPS tensor size limits
            inputs_cpu = tokenizer(text, return_tensors="pt")
            model_cpu = model.to("cpu")
            with torch.inference_mode():
                outputs = model_cpu.generate(
                    **inputs_cpu,
                    max_new_tokens=10,
                    do_sample=False,
                    temperature=None
                )
            response = tokenizer.decode(outputs[0], skip_special_tokens=False)
            # Move model back to MPS for future operations
            model = model.to(device)
        else:
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    temperature=None
                )
            response = tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        print(f"   Test prompt: '{test_prompt}'")
        print(f"   ✅ Model generation test passed")
        print(f"   Response (first 100 chars): {response[:100]}...")
        
    except Exception as e:
        print(f"⚠️  Generation test failed: {e}")
        print("   Model loaded but generation test had issues")
        print("   This is okay - you can still proceed with evaluation")
    
    print("\n" + "=" * 60)
    print("✅ Base model loaded and ready for evaluation!")
    print("=" * 60)
    
    return model, tokenizer, device, dtype

if __name__ == "__main__":
    model, tokenizer, device, dtype = load_base_model()
    
    if model is None:
        print("\n❌ Failed to load model. Please check errors above.")
        sys.exit(1)
    else:
        print("\n✅ Model loading completed successfully!")
        print(f"\nYou can now use this model for:")
        print("  - SST-2 sentiment evaluation")
        print("  - WikiText-2 perplexity evaluation")
        print("  - Probing analysis")
        sys.exit(0)

