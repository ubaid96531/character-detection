"""
YOLO-based character detection for Task 1.
Uses YOLO11 to detect people in video frames.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Detection:
    """Represents a single detection."""
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    confidence: float
    class_id: int
    class_name: str


class CharacterDetector:
    """YOLO11-based person and vehicle detector."""
    
    # COCO class IDs to detect: person, bicycle, car, motorcycle, bus, truck, horse, elephant, bear, zebra
    TARGET_CLASSES = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
        17: "horse",
        20: "elephant",
        21: "bear",
        22: "zebra",
        23: "giraffe",
        24: "backpack",
    }
    
    def __init__(self, model_name: str = "yolo11n.pt", confidence_threshold: float = 0.25):
        """
        Initialize detector.
        
        Args:
            model_name: YOLO model name (yolo11n.pt, yolo11s.pt, etc.)
            confidence_threshold: Minimum confidence for detection
        """
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect people and vehicles in frame.
        
        Args:
            frame: Input image (BGR format)
            
        Returns:
            List of Detection objects
        """
        results = self.model(frame, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            
            for box in boxes:
                conf = float(box.conf[0])
                if conf < self.confidence_threshold:
                    continue
                
                class_id = int(box.cls[0])
                if class_id not in self.TARGET_CLASSES:
                    continue  # Only detect persons and vehicles
                
                # Get bounding box coordinates
                x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy().astype(int)
                class_name = self.TARGET_CLASSES[class_id]
                
                detections.append(Detection(
                    bbox=(x_min, y_min, x_max, y_max),
                    confidence=conf,
                    class_id=class_id,
                    class_name=class_name
                ))
        
        return detections
    
    def detect_largest_person(self, frame: np.ndarray) -> Optional[Detection]:
        """Detect the largest person in frame (by area)."""
        detections = self.detect(frame)
        
        if not detections:
            return None
        
        # Find largest by area
        largest = max(detections, key=lambda d: 
            (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
        
        return largest
    
    def draw_boxes(self, frame: np.ndarray, detections: List[Detection], 
                   color: Tuple[int, int, int] = (0, 255, 0),
                   thickness: int = 2) -> np.ndarray:
        """Draw bounding boxes on frame."""
        result = frame.copy()
        
        for det in detections:
            x_min, y_min, x_max, y_max = det.bbox
            
            # Draw rectangle
            cv2.rectangle(result, (x_min, y_min), (x_max, y_max), color, thickness)
            
            # Draw label
            label = f"{det.class_name}: {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y = max(y_min, label_size[1] + 10)
            
            cv2.rectangle(result, (x_min, y_min - label_size[1] - 10),
                         (x_min + label_size[0], y_min), color, -1)
            cv2.putText(result, label, (x_min, y_min - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return result


def extract_roi(frame: np.ndarray, bbox: Tuple[int, int, int, int], 
                padding: int = 0) -> np.ndarray:
    """
    Extract ROI from frame using bounding box.
    
    Args:
        frame: Input frame
        bbox: (x_min, y_min, x_max, y_max)
        padding: Extra pixels around ROI
        
    Returns:
        ROI as numpy array
    """
    x_min, y_min, x_max, y_max = bbox
    
    # Apply padding
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(frame.shape[1], x_max + padding)
    y_max = min(frame.shape[0], y_max + padding)
    
    return frame[y_min:y_max, x_min:x_max].copy()


def create_roi_mask(roi_shape: Tuple[int, int], blur_edges: bool = True,
                    kernel_size: int = 21) -> np.ndarray:
    """
    Create a mask for ROI blending.
    
    Args:
        roi_shape: (height, width) of ROI
        blur_edges: Whether to feather edges
        kernel_size: Size of Gaussian blur kernel
        
    Returns:
        Mask array (0-255)
    """
    h, w = roi_shape[:2]
    mask = np.ones((h, w), dtype=np.uint8) * 255
    
    if blur_edges:
        # Create alpha channel with feathered edges
        mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
    
    return mask
