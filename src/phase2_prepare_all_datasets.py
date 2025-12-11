#!/usr/bin/env python3
"""
Prepare all evaluation datasets (SST-2 and WikiText-2).
This script downloads and prepares both datasets for Phase 2 evaluation.
"""

import sys
from pathlib import Path

# Add src to path to import our modules
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

def main():
    print("=" * 60)
    print("Preparing All Evaluation Datasets")
    print("=" * 60)
    
    # Prepare SST-2
    print("\n" + "=" * 60)
    print("Step 1: Preparing SST-2 Dataset")
    print("=" * 60)
    try:
        from phase2_prepare_sst2 import prepare_sst2
        success1, _ = prepare_sst2()
    except ImportError as e:
        print(f"❌ Could not import prepare_sst2: {e}")
        success1 = False
    
    # Prepare WikiText-2
    print("\n" + "=" * 60)
    print("Step 2: Preparing WikiText-2 Dataset")
    print("=" * 60)
    try:
        from phase2_prepare_wikitext2 import prepare_wikitext2
        success2, _ = prepare_wikitext2()
    except ImportError as e:
        print(f"❌ Could not import prepare_wikitext2: {e}")
        success2 = False
    
    # Summary
    print("\n" + "=" * 60)
    print("Preparation Summary")
    print("=" * 60)
    print(f"SST-2: {'✅ Ready' if success1 else '❌ Failed'}")
    print(f"WikiText-2: {'✅ Ready' if success2 else '❌ Failed'}")
    
    if success1 and success2:
        print("\n✅ All datasets prepared successfully!")
        print("\n📋 Next Steps:")
        print("   1. Proceed to Phase 2: Baseline Evaluation")
        print("   2. Use SST-2 for sentiment classification evaluation")
        print("   3. Use WikiText-2 for perplexity evaluation")
        return True
    else:
        print("\n❌ Some datasets failed to prepare. Please check errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


