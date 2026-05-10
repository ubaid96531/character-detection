#!/usr/bin/env python3
"""
Project Antigravity - OEL Lab AI Assignment
Main entry point for both tasks.

Usage:
    python main.py --task 1 --input video.mp4
    python main.py --task 2 --input video1.mp4 video2.mp4
"""

import sys
import argparse
import subprocess
from pathlib import Path


def run_task1(args):
    """Run Task 1 pipeline."""
    cmd = [
        sys.executable, "run_task1.py",
        "--input", args.input[0],
        "--output", args.output or "outputs/task1",
        "--model", args.yolo_model,
    ]
    
    if args.stretch:
        cmd.extend(["--stretch", str(args.stretch)])
    if args.method:
        cmd.extend(["--method", args.method])
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode


def run_task2(args):
    """Run Task 2 pipeline."""
    cmd = [
        sys.executable, "run_task2.py",
        "--input"
    ] + args.input
    
    cmd.extend(["--output", args.output or "outputs/task2"])
    cmd.extend(["--model-type", args.model_type])
    cmd.extend(["--yolo-model", args.yolo_model])
    
    if args.clip_duration:
        cmd.extend(["--clip-duration", str(args.clip_duration)])
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Project Antigravity - OEL Lab AI Assignment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Task 1: Character detection with distortion
  python main.py --task 1 --input horizon.mp4
  
  # Task 2: Trailer generation
  python main.py --task 2 --input lotr.mp4 uncharted.mp4 need_for_speed.mp4
  
  # Task 2 with custom settings
  python main.py --task 2 --input *.mp4 --model-type logistic --clip-duration 5.0
        """
    )
    
    parser.add_argument("--task", type=int, choices=[1, 2], required=True,
                       help="Which task to run (1 or 2)")
    parser.add_argument("--input", "-i", nargs="+", required=True,
                       help="Input video file(s)")
    parser.add_argument("--output", "-o", default=None,
                       help="Output directory")
    
    # Task 1 specific
    parser.add_argument("--method", default="parabolic",
                       choices=["parabolic", "sine", "simple", "bulge"],
                       help="[Task 1] Distortion method")
    parser.add_argument("--stretch", type=float, default=None,
                       help="[Task 1] Stretch factor")
    
    # Task 2 specific
    parser.add_argument("--model-type", default="svm",
                       choices=["svm", "logistic", "random_forest", "gradient_boost"],
                       help="[Task 2] Classifier type")
    parser.add_argument("--clip-duration", type=float, default=None,
                       help="[Task 2] Clip duration in seconds")
    
    # Common
    parser.add_argument("--yolo-model", default="yolo11n.pt",
                       help="YOLO model name (default: yolo11n.pt)")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("PROJECT ANTIGRAVITY")
    print("OEL Lab AI - Spring 2026")
    print("=" * 70)
    print()
    
    if args.task == 1:
        if len(args.input) > 1:
            print("Warning: Task 1 only uses the first input file")
        return run_task1(args)
    else:
        return run_task2(args)


if __name__ == "__main__":
    sys.exit(main())
