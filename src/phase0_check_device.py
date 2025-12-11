#!/usr/bin/env python3
"""
Device verification script for Phase 0.
Checks available compute devices (GPU, MPS, CPU) and their capabilities.
"""

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

import sys

def check_device():
    """Check and report available compute devices."""
    print("=" * 60)
    print("Device Availability Check")
    print("=" * 60)
    
    if not TORCH_AVAILABLE:
        print("❌ Cannot check devices - PyTorch not installed")
        print("\nPlease install PyTorch first:")
        print("  pip install torch")
        return None, None
    
    # Check CUDA
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        print(f"✅ CUDA available: Yes")
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            print(f"      Memory: {props.total_memory / 1e9:.2f} GB")
        device = torch.device("cuda")
        dtype = torch.float16
    else:
        print("❌ CUDA available: No")
        device = None
        dtype = None
    
    # Check MPS (Metal Performance Shaders - for Apple Silicon)
    mps_available = torch.backends.mps.is_available() if TORCH_AVAILABLE else False
    if mps_available:
        print(f"✅ MPS (Apple Silicon) available: Yes")
        device = torch.device("mps")
        dtype = torch.float16
    else:
        print("❌ MPS available: No")
    
    # CPU fallback
    if not cuda_available and not mps_available and TORCH_AVAILABLE:
        print("⚠️  Using CPU (slower, but will work)")
        device = torch.device("cpu")
        dtype = torch.float32
    
    print("\n" + "=" * 60)
    print("Recommended Settings:")
    print("=" * 60)
    if device is not None:
        print(f"Device: {device}")
        print(f"Default dtype: {dtype}")
    
    # Memory check
    if cuda_available:
        memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if memory_gb < 8:
            print(f"\n⚠️  Warning: GPU has {memory_gb:.2f} GB memory.")
            print("   Consider using 4-bit quantization for training.")
        else:
            print(f"\n✅ GPU memory ({memory_gb:.2f} GB) should be sufficient.")
    
    # PyTorch and Transformers versions
    print("\n" + "=" * 60)
    print("Library Versions:")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__}")
    try:
        import transformers
        print(f"Transformers: {transformers.__version__}")
    except ImportError:
        print("Transformers: Not installed")
    
    try:
        import peft
        print(f"PEFT: {peft.__version__}")
    except ImportError:
        print("PEFT: Not installed")
    
    print("\n" + "=" * 60)
    return device, dtype

if __name__ == "__main__":
    try:
        device, dtype = check_device()
        if device is not None:
            print("\n✅ Device check completed successfully!")
            sys.exit(0)
        else:
            print("\n⚠️  Please install PyTorch to check devices.")
            sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error during device check: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
