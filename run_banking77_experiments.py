#!/usr/bin/env python3
"""
Banking77 Experiment Runner

This script runs the complete Banking77 experiment pipeline for both k=1 and k=5 scenarios.
It compares our adaptive self-learning framework against baseline methods.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

def run_experiment(k_shot: int, output_base_dir: str = "./results/banking77"):
    """Run Banking77 experiment for given k-shot setting."""
    
    print(f"\n{'='*60}")
    print(f"RUNNING BANKING77 EXPERIMENT - K={k_shot} SHOT")
    print(f"{'='*60}")
    
    # Configuration file
    config_file = f"config/banking77_k{k_shot}.yaml"
    
    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{output_base_dir}/k{k_shot}_{timestamp}"
    
    # Command to run
    cmd = [
        sys.executable, "experiments/run_banking77.py",
        "--config", config_file,
        "--output-dir", output_dir,
        "--k-shot", str(k_shot),
        "--seed", "42"
    ]
    
    print(f"Command: {' '.join(cmd)}")
    print(f"Output directory: {output_dir}")
    
    try:
        # Run the experiment
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)  # 1 hour timeout
        
        if result.returncode == 0:
            print(f"✅ K={k_shot} experiment completed successfully!")
            print(f"📁 Results saved to: {output_dir}")
            
            # Print stdout if available
            if result.stdout:
                print("\nExperiment Output:")
                print("-" * 40)
                print(result.stdout)
        else:
            print(f"❌ K={k_shot} experiment failed!")
            print(f"Return code: {result.returncode}")
            if result.stderr:
                print("Error output:")
                print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ K={k_shot} experiment timed out after 1 hour!")
        return False
    except Exception as e:
        print(f"💥 K={k_shot} experiment crashed: {e}")
        return False
    
    return True

def main():
    """Main function to run all Banking77 experiments."""
    
    parser = argparse.ArgumentParser(description="Run Banking77 Experiments")
    parser.add_argument("--k-shots", nargs="+", type=int, choices=[1, 5], 
                       default=[1, 5], help="K-shot values to run (default: 1 5)")
    parser.add_argument("--output-dir", type=str, default="./results/banking77",
                       help="Base output directory")
    parser.add_argument("--install-deps", action="store_true",
                       help="Install required dependencies first")
    
    args = parser.parse_args()
    
    print("🚀 Banking77 Experiment Pipeline")
    print("=" * 60)
    print(f"K-shot values: {args.k_shots}")
    print(f"Output directory: {args.output_dir}")
    print("=" * 60)
    
    # Install dependencies if requested
    if args.install_deps:
        print("📦 Installing dependencies...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                         check=True)
            print("✅ Dependencies installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install dependencies: {e}")
            return 1
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run experiments
    success_count = 0
    total_count = len(args.k_shots)
    
    for k_shot in args.k_shots:
        if run_experiment(k_shot, args.output_dir):
            success_count += 1
    
    # Summary
    print(f"\n{'='*60}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"Total experiments: {total_count}")
    print(f"Successful: {success_count}")
    print(f"Failed: {total_count - success_count}")
    
    if success_count == total_count:
        print("🎉 All experiments completed successfully!")
        return 0
    else:
        print("⚠️  Some experiments failed. Check the logs above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)