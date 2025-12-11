#!/usr/bin/env python3
"""Quick script to create all necessary directories."""
import os

dirs = [
    "outputs/lora_adapter",
    "outputs/eval_baseline",
    "outputs/eval_lora",
    "outputs/probing",
]

for dir_path in dirs:
    os.makedirs(dir_path, exist_ok=True)
    print(f"✅ Created: {dir_path}")

print("\n✅ All directories created successfully!")


