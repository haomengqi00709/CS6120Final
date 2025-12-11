#!/usr/bin/env python3
"""
Dataset validation script for Phase 1.
Validates the custom dataset format and displays sample entries.
"""

import json
import os
from pathlib import Path

def validate_dataset(file_path):
    """Validate the custom dataset JSONL file."""
    print("=" * 60)
    print("Custom Dataset Validation")
    print("=" * 60)
    
    if not os.path.exists(file_path):
        print(f"❌ Error: Dataset file not found at {file_path}")
        return False
    
    entries = []
    errors = []
    
    # Read and validate each line
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                entry = json.loads(line)
                
                # Check required fields
                if 'instruction' not in entry:
                    errors.append(f"Line {line_num}: Missing 'instruction' field")
                    continue
                
                if 'response' not in entry:
                    errors.append(f"Line {line_num}: Missing 'response' field")
                    continue
                
                # Validate field types
                if not isinstance(entry['instruction'], str):
                    errors.append(f"Line {line_num}: 'instruction' must be a string")
                    continue
                
                if not isinstance(entry['response'], str):
                    errors.append(f"Line {line_num}: 'response' must be a string")
                    continue
                
                # Check if fields are non-empty
                if not entry['instruction'].strip():
                    errors.append(f"Line {line_num}: 'instruction' is empty")
                    continue
                
                if not entry['response'].strip():
                    errors.append(f"Line {line_num}: 'response' is empty")
                    continue
                
                entries.append(entry)
                
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: Invalid JSON - {e}")
    
    # Print results
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total valid entries: {len(entries)}")
    print(f"   Total errors: {len(errors)}")
    
    if errors:
        print(f"\n❌ Errors found:")
        for error in errors[:10]:  # Show first 10 errors
            print(f"   {error}")
        if len(errors) > 10:
            print(f"   ... and {len(errors) - 10} more errors")
        return False
    
    if len(entries) < 20:
        print(f"\n⚠️  Warning: Dataset has only {len(entries)} entries. Recommended: 20-50 entries.")
    elif len(entries) > 50:
        print(f"\n⚠️  Warning: Dataset has {len(entries)} entries. Recommended: 20-50 entries.")
    else:
        print(f"\n✅ Dataset size is within recommended range (20-50 entries).")
    
    # Display sample entries
    print(f"\n📝 Sample Entries (first 3):")
    print("-" * 60)
    for i, entry in enumerate(entries[:3], 1):
        print(f"\nSample {i}:")
        print(f"  Instruction: {entry['instruction'][:80]}{'...' if len(entry['instruction']) > 80 else ''}")
        print(f"  Response: {entry['response'][:80]}{'...' if len(entry['response']) > 80 else ''}")
    
    # Statistics
    avg_instruction_len = sum(len(e['instruction']) for e in entries) / len(entries)
    avg_response_len = sum(len(e['response']) for e in entries) / len(entries)
    
    print(f"\n📈 Dataset Statistics:")
    print(f"   Average instruction length: {avg_instruction_len:.1f} characters")
    print(f"   Average response length: {avg_response_len:.1f} characters")
    
    print("\n" + "=" * 60)
    print("✅ Dataset validation completed successfully!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    # Get the dataset file path
    project_root = Path(__file__).parent.parent
    dataset_path = project_root / "data" / "custom_dataset.jsonl"
    
    success = validate_dataset(dataset_path)
    
    if success:
        print("\n✅ Dataset is valid and ready for fine-tuning!")
        exit(0)
    else:
        print("\n❌ Dataset validation failed. Please fix the errors above.")
        exit(1)

