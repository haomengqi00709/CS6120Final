#!/usr/bin/env python3
"""
Main Pipeline Script for CS6120 LoRA + Probing Project
Runs all phases in sequence: Setup → Dataset → Baseline → LoRA → Post-Eval → Visualization
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import json

# Add src to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

class PipelineRunner:
    """Main pipeline orchestrator."""
    
    def __init__(self, skip_phases=None, verbose=True):
        self.skip_phases = skip_phases or []
        self.verbose = verbose
        self.results = {}
        self.start_time = datetime.now()
        
    def log(self, message, level="INFO"):
        """Print log message with timestamp."""
        if self.verbose:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] [{level}] {message}")
    
    def run_phase(self, phase_num, phase_name, func, *args, **kwargs):
        """Run a phase with error handling."""
        if phase_num in self.skip_phases:
            self.log(f"⏭️  Skipping Phase {phase_num}: {phase_name}", "SKIP")
            return None
        
        self.log(f"🚀 Starting Phase {phase_num}: {phase_name}", "PHASE")
        try:
            result = func(*args, **kwargs)
            self.log(f"✅ Phase {phase_num} completed successfully", "SUCCESS")
            self.results[f"phase_{phase_num}"] = {
                "name": phase_name,
                "status": "success",
                "result": result
            }
            return result
        except Exception as e:
            self.log(f"❌ Phase {phase_num} failed: {e}", "ERROR")
            self.results[f"phase_{phase_num}"] = {
                "name": phase_name,
                "status": "failed",
                "error": str(e)
            }
            if phase_num in [0, 1, 2]:  # Critical phases
                self.log(f"⚠️  Critical phase failed. Stopping pipeline.", "ERROR")
                raise
            return None
    
    def phase0_setup(self):
        """Phase 0: Setup & Environment"""
        self.log("Checking device availability...")
        try:
            from phase0_check_device import check_device
            device, dtype = check_device()
            return {"device": str(device), "dtype": str(dtype)}
        except Exception as e:
            self.log(f"Device check failed: {e}", "WARNING")
            return None
    
    def phase1_dataset(self):
        """Phase 1: Create Custom Dataset"""
        # Check if dataset already exists
        dataset_path = project_root / "data" / "custom_dataset.jsonl"
        if dataset_path.exists():
            self.log("Custom dataset already exists. Skipping conversion.")
            # Validate it
            try:
                from phase1_validate_dataset import validate_dataset
                validate_dataset(dataset_path)
                return {"status": "exists", "validated": True}
            except:
                return {"status": "exists", "validated": False}
        
        # Convert profile to dataset
        profile_path = project_root / "data" / "Jason_Profile_70.json"
        if not profile_path.exists():
            self.log("Profile file not found. Skipping dataset creation.", "WARNING")
            return None
        
        try:
            from phase1_convert_profile_to_dataset import convert_profile_to_dataset
            num_entries = convert_profile_to_dataset(profile_path, dataset_path)
            return {"num_entries": num_entries}
        except Exception as e:
            self.log(f"Dataset conversion failed: {e}", "ERROR")
            raise
    
    def phase2_baseline(self):
        """Phase 2: Baseline Evaluation (Pre-LoRA)"""
        # Check if results already exist
        baseline_dir = project_root / "outputs" / "eval_baseline"
        if (baseline_dir / "sst2_results.json").exists() and \
           (baseline_dir / "wikitext2_ppl.json").exists() and \
           (baseline_dir / "probing_results.json").exists():
            self.log("Baseline results already exist. Loading results...")
            try:
                with open(baseline_dir / "sst2_results.json") as f:
                    sst2 = json.load(f)
                with open(baseline_dir / "wikitext2_ppl.json") as f:
                    wikitext2 = json.load(f)
                with open(baseline_dir / "probing_results.json") as f:
                    probing = json.load(f)
                
                return {
                    "sst2_accuracy": sst2.get("accuracy", 0),
                    "wikitext2_ppl": wikitext2.get("average_perplexity", 0),
                    "probing_best_layer": probing.get("best_layer", {}).get("layer_idx", -1),
                    "status": "loaded_from_existing"
                }
            except Exception as e:
                self.log(f"Error loading existing results: {e}", "WARNING")
        
        # Run baseline evaluation
        try:
            from phase2_run_baseline_eval import main as run_baseline
            success = run_baseline()
            if success:
                # Load results
                with open(baseline_dir / "sst2_results.json") as f:
                    sst2 = json.load(f)
                with open(baseline_dir / "wikitext2_ppl.json") as f:
                    wikitext2 = json.load(f)
                with open(baseline_dir / "probing_results.json") as f:
                    probing = json.load(f)
                
                return {
                    "sst2_accuracy": sst2.get("accuracy", 0),
                    "wikitext2_ppl": wikitext2.get("average_perplexity", 0),
                    "probing_best_layer": probing.get("best_layer", {}).get("layer_idx", -1),
                    "status": "completed"
                }
            return None
        except Exception as e:
            self.log(f"Baseline evaluation failed: {e}", "ERROR")
            raise
    
    def phase3_lora(self):
        """Phase 3: LoRA Fine-tuning"""
        # Check if LoRA adapter already exists
        adapter_dir = project_root / "outputs" / "lora_adapter"
        if adapter_dir.exists() and any(adapter_dir.iterdir()):
            self.log("LoRA adapter already exists. Skipping fine-tuning.")
            return {"status": "exists"}
        
        # Check if fine-tuning script exists
        finetune_script = project_root / "src" / "phase3_finetune_lora.py"
        if not finetune_script.exists():
            self.log("LoRA fine-tuning script not found. Skipping Phase 3.", "WARNING")
            return {"status": "script_not_found"}
        
        try:
            # Import and run fine-tuning
            import importlib.util
            spec = importlib.util.spec_from_file_location("phase3_finetune_lora", finetune_script)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            if hasattr(module, 'main'):
                result = module.main()
                return {"status": "completed", "result": result}
            else:
                self.log("Fine-tuning script has no main() function.", "WARNING")
                return {"status": "no_main_function"}
        except Exception as e:
            self.log(f"LoRA fine-tuning failed: {e}", "ERROR")
            return {"status": "failed", "error": str(e)}
    
    def phase4_post_eval(self):
        """Phase 4: Post-Finetuning Evaluation"""
        # Check if LoRA adapter exists
        adapter_dir = project_root / "outputs" / "lora_adapter"
        if not adapter_dir.exists() or not any(adapter_dir.iterdir()):
            self.log("No LoRA adapter found. Skipping post-evaluation.", "WARNING")
            return {"status": "no_adapter"}
        
        # Check if results already exist
        lora_eval_dir = project_root / "outputs" / "eval_lora"
        if (lora_eval_dir / "sst2_results.json").exists() and \
           (lora_eval_dir / "wikitext2_ppl.json").exists() and \
           (lora_eval_dir / "probing_results.json").exists():
            self.log("Post-LoRA results already exist. Loading results...")
            try:
                with open(lora_eval_dir / "sst2_results.json") as f:
                    sst2 = json.load(f)
                with open(lora_eval_dir / "wikitext2_ppl.json") as f:
                    wikitext2 = json.load(f)
                with open(lora_eval_dir / "probing_results.json") as f:
                    probing = json.load(f)
                
                return {
                    "sst2_accuracy": sst2.get("accuracy", 0),
                    "wikitext2_ppl": wikitext2.get("average_perplexity", 0),
                    "probing_best_layer": probing.get("best_layer", {}).get("layer_idx", -1),
                    "status": "loaded_from_existing"
                }
            except Exception as e:
                self.log(f"Error loading existing results: {e}", "WARNING")
        
        # Run post-evaluation (reuse Phase 2 scripts with LoRA adapter)
        self.log("Running post-LoRA evaluation...")
        # Note: This would need to be implemented in Phase 4 scripts
        return {"status": "not_implemented"}
    
    def phase5_visualization(self):
        """Phase 5: Visualization & Analysis"""
        viz_script = project_root / "src" / "phase5_viz.py"
        if not viz_script.exists():
            self.log("Visualization script not found. Skipping Phase 5.", "WARNING")
            return {"status": "script_not_found"}
        
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("phase5_viz", viz_script)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            if hasattr(module, 'main'):
                result = module.main()
                return {"status": "completed", "result": result}
            else:
                self.log("Visualization script has no main() function.", "WARNING")
                return {"status": "no_main_function"}
        except Exception as e:
            self.log(f"Visualization failed: {e}", "ERROR")
            return {"status": "failed", "error": str(e)}
    
    def run(self):
        """Run the complete pipeline."""
        self.log("=" * 70)
        self.log("CS6120 Project Pipeline - LoRA + Probing")
        self.log("=" * 70)
        self.log(f"Start time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.log(f"Skipping phases: {self.skip_phases if self.skip_phases else 'None'}")
        self.log("")
        
        # Phase 0: Setup
        self.run_phase(0, "Setup & Environment", self.phase0_setup)
        
        # Phase 1: Dataset
        self.run_phase(1, "Create Custom Dataset", self.phase1_dataset)
        
        # Phase 2: Baseline Evaluation
        baseline_results = self.run_phase(2, "Baseline Evaluation", self.phase2_baseline)
        
        # Phase 3: LoRA Fine-tuning
        lora_results = self.run_phase(3, "LoRA Fine-tuning", self.phase3_lora)
        
        # Phase 4: Post-Finetuning Evaluation
        if lora_results and lora_results.get("status") != "script_not_found":
            post_results = self.run_phase(4, "Post-Finetuning Evaluation", self.phase4_post_eval)
        else:
            self.log("⏭️  Skipping Phase 4 (no LoRA adapter)", "SKIP")
        
        # Phase 5: Visualization
        self.run_phase(5, "Visualization & Analysis", self.phase5_visualization)
        
        # Summary
        end_time = datetime.now()
        duration = end_time - self.start_time
        
        self.log("")
        self.log("=" * 70)
        self.log("Pipeline Summary")
        self.log("=" * 70)
        self.log(f"Total duration: {duration}")
        self.log(f"Completed phases: {len([r for r in self.results.values() if r.get('status') == 'success'])}")
        self.log(f"Failed phases: {len([r for r in self.results.values() if r.get('status') == 'failed'])}")
        self.log(f"Skipped phases: {len(self.skip_phases)}")
        
        # Save pipeline results
        results_file = project_root / "outputs" / "pipeline_results.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump({
                "start_time": self.start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "duration_seconds": duration.total_seconds(),
                "results": self.results
            }, f, indent=2)
        
        self.log(f"Pipeline results saved to: {results_file}")
        self.log("=" * 70)
        
        return self.results

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="CS6120 Project Pipeline - LoRA + Probing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all phases
  python3 run_pipeline.py
  
  # Skip specific phases
  python3 run_pipeline.py --skip 0 1
  
  # Run only baseline evaluation
  python3 run_pipeline.py --skip 0 1 3 4 5
  
  # Run from Phase 3 onwards
  python3 run_pipeline.py --skip 0 1 2
        """
    )
    
    parser.add_argument(
        '--skip',
        type=int,
        nargs='+',
        default=[],
        help='Phase numbers to skip (0-5)'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    args = parser.parse_args()
    
    # Validate skip phases
    invalid_phases = [p for p in args.skip if p not in range(6)]
    if invalid_phases:
        print(f"Error: Invalid phase numbers: {invalid_phases}")
        print("Valid phases are: 0, 1, 2, 3, 4, 5")
        sys.exit(1)
    
    # Run pipeline
    runner = PipelineRunner(skip_phases=args.skip, verbose=not args.quiet)
    try:
        results = runner.run()
        
        # Exit with error if critical phases failed
        failed_phases = [k for k, v in results.items() if v.get('status') == 'failed']
        if failed_phases:
            critical_failed = [p for p in failed_phases if any(phase in p for phase in ['phase_0', 'phase_1', 'phase_2'])]
            if critical_failed:
                sys.exit(1)
        
        sys.exit(0)
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n\n❌ Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

