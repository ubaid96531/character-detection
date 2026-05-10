#!/usr/bin/env python3
"""
Task 1 Runner: Character Detection & ROI Processing
Project Antigravity - OEL Lab AI Assignment
"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from task1_character_detection.pipeline import Task1Pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Task 1: Character Detection & ROI Processing with Creepy Distortion"
    )
    parser.add_argument("--input", "-i", required=True, nargs="+",
                       help="Input video file path(s)")
    parser.add_argument("--output", "-o", default="outputs/task1",
                       help="Output directory (default: outputs/task1)")
    parser.add_argument("--model", "-m", default="yolo11n.pt",
                       help="YOLO model name (default: yolo11n.pt)")
    parser.add_argument("--method", default="parabolic",
                       choices=["parabolic", "sine", "simple", "bulge"],
                       help="Distortion method (default: parabolic)")
    parser.add_argument("--stretch", "-s", type=float, default=1.8,
                       help="Stretch factor (default: 1.8)")
    parser.add_argument("--confidence", "-c", type=float, default=0.3,
                       help="Detection confidence threshold (default: 0.3)")
    parser.add_argument("--draw-bbox", action="store_true",
                       help="Draw bounding boxes on output")
    
    args = parser.parse_args()
    
    # Setup output
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("PROJECT ANTIGRAVITY - TASK 1")
    print("Character & Vehicle Detection + Creepy Distortion")
    print("=" * 70)
    print(f"\nInput files: {len(args.input)}")
    print(f"Output directory: {output_dir}")
    print(f"YOLO Model: {args.model}")
    print(f"Distortion method: {args.method}")
    print(f"Stretch factor: {args.stretch}")
    print(f"Confidence threshold: {args.confidence}")
    print()
    
    # Initialize pipeline once
    pipeline = Task1Pipeline(
        model_name=args.model,
        confidence_threshold=args.confidence,
        transform_method=args.method,
        stretch_factor=args.stretch
    )
    
    # Process each input video
    for input_file in args.input:
        input_path = Path(input_file)
        if not input_path.exists():
            print(f"Warning: File not found, skipping: {input_file}")
            continue
        
        output_video = output_dir / f"{input_path.stem}_antigravity.mp4"
        debug_video = output_dir / f"{input_path.stem}_debug.mp4"
        
        print(f"\nProcessing: {input_path.name}")
        
        try:
            pipeline.process_video_with_debug(
                str(input_path),
                str(output_video),
                str(debug_video)
            )
            print(f"  Done -> {output_video.name}")
            
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("TASK 1 COMPLETE")
    print("=" * 70)
    print(f"\nAll outputs saved to: {output_dir}")
    print("_antigravity.mp4 = main output with creepy distortion")
    print("_debug.mp4       = side-by-side comparison (original vs processed)")


if __name__ == "__main__":
    main()
