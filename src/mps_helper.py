#!/usr/bin/env python3
"""
Helper functions for handling MPS (Apple Silicon) limitations.
MPS has restrictions on tensor sizes (max 2^32 bytes) and some operations.
"""

import torch

def get_safe_device_for_generation(base_device, model):
    """
    Determine a safe device for generation operations.
    MPS has limitations that can cause issues with large tensors.
    
    Args:
        base_device: The device the model is currently on
        model: The model
    
    Returns:
        device to use for generation
    """
    if base_device.type == "mps":
        # For MPS, consider using CPU for generation to avoid tensor size limits
        # However, this is optional - you can try MPS first
        return base_device  # Try MPS first, fall back if needed
    return base_device

def safe_generate(model, tokenizer, prompt, device, max_new_tokens=50, **kwargs):
    """
    Safely generate text with automatic fallback for MPS issues.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt: Input prompt text
        device: Target device
        max_new_tokens: Maximum tokens to generate
        **kwargs: Additional generation kwargs
    
    Returns:
        generated text
    """
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Try generation on target device
    try:
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                **kwargs
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    except Exception as e:
        if device.type == "mps":
            # Fall back to CPU if MPS fails
            print(f"⚠️  MPS generation failed, falling back to CPU: {e}")
            inputs_cpu = tokenizer(prompt, return_tensors="pt")
            original_device = next(model.parameters()).device
            model_cpu = model.to("cpu")
            
            try:
                with torch.inference_mode():
                    outputs = model_cpu.generate(
                        **inputs_cpu,
                        max_new_tokens=max_new_tokens,
                        **kwargs
                    )
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # Move model back
                model = model.to(original_device)
                return response
            except Exception as e2:
                model = model.to(original_device)
                raise e2
        else:
            raise e

def is_mps_available():
    """Check if MPS is available."""
    return torch.backends.mps.is_available()

def recommend_device():
    """Recommend the best device based on availability."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    elif torch.backends.mps.is_available():
        # Note: MPS has limitations, but can be faster for smaller operations
        return torch.device("mps"), torch.float16
    else:
        return torch.device("cpu"), torch.float32


