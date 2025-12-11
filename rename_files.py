#!/usr/bin/env python3
"""
Rename files according to phase numbering system.
"""

import os
from pathlib import Path

# Mapping: old_name -> new_name
renames = {
    # Phase 0
    "src/check_device.py": "src/phase0_check_device.py",
    
    # Phase 1
    "src/convert_profile_to_dataset.py": "src/phase1_convert_profile_to_dataset.py",
    "src/validate_dataset.py": "src/phase1_validate_dataset.py",
    
    # Phase 2
    "src/prepare_sst2.py": "src/phase2_prepare_sst2.py",
    "src/prepare_wikitext2.py": "src/phase2_prepare_wikitext2.py",
    "src/prepare_all_datasets.py": "src/phase2_prepare_all_datasets.py",
    "src/load_base_model.py": "src/phase2_load_base_model.py",
    "src/eval_sst2.py": "src/phase2_eval_sst2.py",
    "src/eval_ppl.py": "src/phase2_eval_ppl.py",
    "src/probing.py": "src/phase2_probing.py",
    "src/run_baseline_eval.py": "src/phase2_run_baseline_eval.py",
    
    # Root
    "setup_directories.py": "phase0_setup_directories.py",
}

project_root = Path(__file__).parent

print("Renaming files according to phase numbers...")
print("=" * 60)

renamed_count = 0
for old_path, new_path in renames.items():
    old_full = project_root / old_path
    new_full = project_root / new_path
    
    if old_full.exists():
        if new_full.exists():
            print(f"⚠️  Skipping {old_path} - {new_path} already exists")
        else:
            try:
                old_full.rename(new_full)
                print(f"✅ Renamed: {old_path}")
                print(f"   → {new_path}")
                renamed_count += 1
            except Exception as e:
                print(f"❌ Error renaming {old_path}: {e}")
    else:
        print(f"⚠️  Not found: {old_path}")

print("=" * 60)
print(f"\n✅ File renaming complete! ({renamed_count} files renamed)")
print("\n📝 Next steps:")
print("   1. Update imports in files that reference these scripts")
print("   2. Update any documentation that references old filenames")

