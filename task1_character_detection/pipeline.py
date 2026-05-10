"""
Task 1 Pipeline: Character Detection & ROI Processing.
Main pipeline that orchestrates detection, transformation, and reconstruction.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import cv2
import numpy as np
from typing import Optional, List
from tqdm import tqdm

from task1_character_detection.detector import CharacterDetector, extract_roi
from task1_character_detection.transforms import AntigravityTransform, overlay_with_blend
from utils.video_io import VideoReader, VideoWriter


class Task1Pipeline:
    """
    Complete pipeline for Task 1.
    Detects characters, applies creepy distortion, re-inserts into frames.
    """
    
    def __init__(self, model_name: str = "yolo11n.pt", 
                 confidence_threshold: float = 0.5,
                 transform_method: str = "parabolic",
                 stretch_factor: float = 1.8):
        """
        Initialize pipeline.
        
        Args:
            model_name: YOLO model to use
            confidence_threshold: Detection confidence threshold
            transform_method: "parabolic", "sine", "simple", or "bulge"
            stretch_factor: How much to stretch width
        """
        self.detector = CharacterDetector(model_name, confidence_threshold)
        self.transformer = AntigravityTransform()
        self.transform_method = transform_method
        self.stretch_factor = stretch_factor
    
    def process_frame(self, frame: np.ndarray, draw_bbox: bool = False) -> np.ndarray:
        """
        Process single frame.
        
        Args:
            frame: Input frame
            draw_bbox: Whether to draw bounding boxes
            
        Returns:
            Processed frame with transformed character
        """
        # Detect people
        detections = self.detector.detect(frame)
        
        if not detections:
            return frame  # No detections, return original
        
        result_frame = frame.copy()
        
        for detection in detections:
            # Extract ROI
            roi = extract_roi(frame, detection.bbox, padding=5)
            
            if roi.size == 0:
                continue
            
            # Apply creepy transformation
            transformed = self.transformer.apply_creepy_transform(
                roi, method=self.transform_method, stretch_factor=self.stretch_factor
            )
            
            # Overlay back onto frame
            result_frame = overlay_with_blend(
                result_frame, transformed, 0, 0, detection.bbox, edge_blend=True
            )
            
            # Optionally draw bounding box
            if draw_bbox:
                x_min, y_min, x_max, y_max = detection.bbox
                cv2.rectangle(result_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        return result_frame
    
    def process_video(self, input_path: str, output_path: str, 
                     draw_bbox: bool = False, progress: bool = True) -> str:
        """
        Process entire video.
        
        Args:
            input_path: Input video path
            output_path: Output video path
            draw_bbox: Whether to draw bounding boxes
            progress: Show progress bar
            
        Returns:
            Output path
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Open input video
        with VideoReader(str(input_path)) as reader:
            # Create output video writer
            with VideoWriter(str(output_path), reader.fps, reader.width, 
                           reader.height) as writer:
                
                # Process frames
                if progress:
                    pbar = tqdm(total=reader.frame_count, desc="Processing video")
                
                frame_idx = 0
                for frame in reader.get_frames():
                    processed = self.process_frame(frame, draw_bbox=draw_bbox)
                    writer.write_frame(processed)
                    
                    if progress:
                        pbar.update(1)
                    
                    frame_idx += 1
                
                if progress:
                    pbar.close()
        
        print(f"Task 1 complete: {output_path}")
        return str(output_path)
    
    def process_video_with_debug(self, input_path: str, output_path: str,
                                  debug_output_path: Optional[str] = None) -> str:
        """
        Process video with debug visualization showing detection + transformation.
        
        Args:
            input_path: Input video path
            output_path: Main output path
            debug_output_path: Optional side-by-side debug video
            
        Returns:
            Output path
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with VideoReader(str(input_path)) as reader:
            with VideoWriter(str(output_path), reader.fps, reader.width, 
                           reader.height) as writer:
                
                debug_writer = None
                if debug_output_path:
                    debug_path = Path(debug_output_path)
                    debug_path.parent.mkdir(parents=True, exist_ok=True)
                    debug_writer = VideoWriter(str(debug_path), reader.fps, 
                                              reader.width * 2, reader.height)
                
                for frame in tqdm(reader.get_frames(), total=reader.frame_count,
                                desc="Processing"):
                    # Original with detections
                    detections = self.detector.detect(frame)
                    annotated = self.detector.draw_boxes(frame.copy(), detections)
                    
                    # Processed
                    processed = self.process_frame(frame, draw_bbox=False)
                    
                    # Write main output
                    writer.write_frame(processed)
                    
                    # Write debug output if requested
                    if debug_writer:
                        # Side by side
                        debug_frame = np.hstack([annotated, processed])
                        debug_writer.write_frame(debug_frame)
                
                if debug_writer:
                    debug_writer.release()
        
        return str(output_path)


def run_task1(input_video: str, output_dir: str = "outputs/task1",
              model: str = "yolo11n.pt") -> str:
    """
    Run complete Task 1 pipeline.
    
    Args:
        input_video: Path to input video
        output_dir: Directory for outputs
        model: YOLO model name
        
    Returns:
        Path to output video
    """
    input_video = Path(input_video)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Output path
    output_video = output_dir / f"{input_video.stem}_antigravity.mp4"
    debug_video = output_dir / f"{input_video.stem}_debug.mp4"
    
    # Initialize pipeline
    pipeline = Task1Pipeline(
        model_name=model,
        confidence_threshold=0.5,
        transform_method="parabolic",
        stretch_factor=1.8
    )
    
    # Process
    result = pipeline.process_video_with_debug(
        str(input_video), str(output_video), str(debug_video)
    )
    
    print(f"\nTask 1 outputs:")
    print(f"  Main: {output_video}")
    print(f"  Debug: {debug_video}")
    
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Task 1: Character Detection & ROI Processing")
    parser.add_argument("--input", "-i", required=True, help="Input video path")
    parser.add_argument("--output", "-o", default="outputs/task1", help="Output directory")
    parser.add_argument("--model", "-m", default="yolo11n.pt", help="YOLO model")
    parser.add_argument("--method", default="parabolic", 
                       choices=["parabolic", "sine", "simple", "bulge"],
                       help="Transformation method")
    parser.add_argument("--stretch", "-s", type=float, default=1.8,
                       help="Stretch factor")
    
    args = parser.parse_args()
    
    # Run
    pipeline = Task1Pipeline(
        model_name=args.model,
        transform_method=args.method,
        stretch_factor=args.stretch
    )
    
    output_video = Path(args.output) / f"{Path(args.input).stem}_antigravity.mp4"
    debug_video = Path(args.output) / f"{Path(args.input).stem}_debug.mp4"
    
    pipeline.process_video_with_debug(args.input, str(output_video), str(debug_video))
