"""
"Antigravity" creepy distortion transformations for Task 1.
Implements the "creepy wide" effect and other unsettling transformations.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from scipy import ndimage


class AntigravityTransform:
    """
    Implements the "creepy wide" distortion effect.
    Makes characters look bloated and unnatural like a funhouse mirror.
    """
    
    def __init__(self, method: str = "parabolic"):
        """
        Initialize transform.
        
        Args:
            method: "parabolic" (progressive stretch) or "sine" (wave displacement)
        """
        self.method = method
    
    def apply_wide_distortion(self, roi: np.ndarray, stretch_factor: float = 3.0,
                              center_weight: float = 2.0) -> np.ndarray:
        """
        Apply horizontal distortion that stretches more toward the center.
        Output is WIDER than input - the bounding box grows horizontally.
        
        To change stretch amount: modify stretch_factor (e.g. 2.0=double, 4.0=quadruple)
        To change bulge shape: modify center_weight (higher = more center-heavy bulge)
        
        Args:
            roi: Input ROI image
            stretch_factor: How much WIDER the output is vs input (4.0 = 4x wider)
            center_weight: How much more the center bulges vs edges
            
        Returns:
            Distorted ROI (wider than input)
        """
        h, w = roi.shape[:2]
        # Output is stretch_factor times wider
        new_w = int(w * stretch_factor)

        # For each pixel in the OUTPUT, find where it came from in INPUT
        map_x = np.zeros((h, new_w), dtype=np.float32)
        map_y = np.zeros((h, new_w), dtype=np.float32)

        # Vectorized: compute all x positions at once (no Python loop)
        xs = np.arange(new_w, dtype=np.float32)
        norm_xs = (xs / new_w) * 2 - 1                          # -1..+1
        weights = 1 + (center_weight - 1) * (1 - norm_xs ** 2)  # parabolic weight
        src_xs = ((norm_xs / weights) * 0.5 + 0.5) * w
        src_xs = np.clip(src_xs, 0, w - 1)

        # Broadcast across all rows
        map_x = np.tile(src_xs, (h, 1)).astype(np.float32)
        map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, new_w))

        # Apply remapping - output is new_w wide
        distorted = cv2.remap(roi, map_x, map_y, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        return distorted
    
    def apply_sine_wave_distortion(self, roi: np.ndarray, amplitude: float = 20.0,
                                   frequency: float = 0.1,
                                   stretch_factor: float = 1.5) -> np.ndarray:
        """
        Apply sine wave horizontal displacement for unsettling effect.
        
        Args:
            roi: Input ROI image
            amplitude: Wave amplitude (pixels)
            frequency: Wave frequency
            stretch_factor: Horizontal stretch
            
        Returns:
            Distorted ROI
        """
        h, w = roi.shape[:2]
        new_w = int(w * stretch_factor)
        
        # Create distortion map
        map_x = np.zeros((h, new_w), dtype=np.float32)
        map_y = np.zeros((h, new_w), dtype=np.float32)
        
        for y in range(h):
            for x in range(new_w):
                # Sine wave displacement
                displacement = amplitude * np.sin(y * frequency * 2 * np.pi)
                
                # Map back to original
                orig_x = (x / new_w) * w + displacement
                orig_x = np.clip(orig_x, 0, w - 1)
                
                map_x[y, x] = orig_x
                map_y[y, x] = y
        
        # Apply remapping
        distorted = cv2.remap(roi, map_x, map_y, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        
        return distorted
    
    def apply_simple_stretch(self, roi: np.ndarray, stretch_factor: float = 1.8) -> np.ndarray:
        """
        Simple horizontal stretch (fallback method).
        
        Args:
            roi: Input ROI image
            stretch_factor: Width multiplier
            
        Returns:
            Stretched ROI
        """
        h, w = roi.shape[:2]
        new_w = int(w * stretch_factor)
        return cv2.resize(roi, (new_w, h), interpolation=cv2.INTER_LINEAR)
    
    def apply_bulge_effect(self, roi: np.ndarray, bulge_strength: float = 0.5) -> np.ndarray:
        """
        Apply bulge effect - center expands outward.
        
        Args:
            roi: Input ROI image
            bulge_strength: How much to bulge (0-1)
            
        Returns:
            Bulged ROI
        """
        h, w = roi.shape[:2]
        
        # Create coordinate maps
        map_x = np.zeros((h, w), dtype=np.float32)
        map_y = np.zeros((h, w), dtype=np.float32)
        
        center_x, center_y = w / 2, h / 2
        
        for y in range(h):
            for x in range(w):
                # Distance from center
                dx = (x - center_x) / center_x
                dy = (y - center_y) / center_y
                
                # Bulge formula
                r = np.sqrt(dx**2 + dy**2)
                bulge = 1 + bulge_strength * (1 - r) if r < 1 else 1
                
                # Map coordinates
                map_x[y, x] = center_x + dx * center_x * bulge
                map_y[y, x] = center_y + dy * center_y * bulge
        
        # Apply remapping
        bulged = cv2.remap(roi, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        
        return bulged
    
    def apply_creepy_transform(self, roi: np.ndarray, method: str = "parabolic",
                              stretch_factor: float = 1.8) -> np.ndarray:
        """
        Apply the main "antigravity" creepy transformation.
        
        Args:
            roi: Input ROI
            method: "parabolic", "sine", "simple", or "bulge"
            stretch_factor: How much to stretch
            
        Returns:
            Transformed ROI
        """
        if method == "parabolic":
            return self.apply_wide_distortion(roi, stretch_factor)
        elif method == "sine":
            return self.apply_sine_wave_distortion(roi, stretch_factor=stretch_factor)
        elif method == "bulge":
            return self.apply_bulge_effect(roi)
        else:
            return self.apply_simple_stretch(roi, stretch_factor)


def add_edge_blur(roi: np.ndarray, kernel_size: int = 21) -> np.ndarray:
    """
    Add Gaussian blur to edges for melting effect.
    
    Args:
        roi: Input ROI
        kernel_size: Size of blur kernel
        
    Returns:
        ROI with blurred edges
    """
    h, w = roi.shape[:2]
    
    # Create feathered mask
    mask = np.ones((h, w), dtype=np.float32)
    
    # Fade edges
    fade_pixels = min(h, w) // 4
    
    # Top fade
    mask[:fade_pixels, :] *= np.linspace(0, 1, fade_pixels)[:, None]
    # Bottom fade
    mask[-fade_pixels:, :] *= np.linspace(1, 0, fade_pixels)[:, None]
    # Left fade
    mask[:, :fade_pixels] *= np.linspace(0, 1, fade_pixels)[None, :]
    # Right fade
    mask[:, -fade_pixels:] *= np.linspace(1, 0, fade_pixels)[None, :]
    
    # Apply Gaussian blur to mask for soft edges
    mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
    
    # Apply mask
    if roi.shape[2] == 3:
        result = roi * mask[:, :, None]
    else:
        result = roi * mask[:, :, None]
        result = np.clip(result, 0, 255).astype(np.uint8)
    
    return result.astype(np.uint8)


def overlay_with_blend(frame: np.ndarray, transformed_roi: np.ndarray, 
                       x: int, y: int, original_bbox: Tuple[int, int, int, int],
                       edge_blend: bool = True) -> np.ndarray:
    """
    Overlay transformed ROI back onto frame with blending.
    
    Args:
        frame: Original frame
        transformed_roi: Processed ROI
        x, y: Position to place ROI (centered on original bbox)
        original_bbox: Original (x_min, y_min, x_max, y_max)
        edge_blend: Whether to blend edges
        
    Returns:
        Frame with ROI overlayed
    """
    result = frame.copy()
    roi_h, roi_w = transformed_roi.shape[:2]
    
    x_min, y_min, x_max, y_max = original_bbox
    orig_w = x_max - x_min
    orig_h = y_max - y_min
    
    # Calculate position (center the transformed ROI on original location)
    new_x = x_min - (roi_w - orig_w) // 2
    new_y = y_min - (roi_h - orig_h) // 2
    
    # Ensure within bounds
    x_start = max(0, new_x)
    y_start = max(0, new_y)
    x_end = min(frame.shape[1], new_x + roi_w)
    y_end = min(frame.shape[0], new_y + roi_h)
    
    # Calculate ROI slice
    roi_x_start = max(0, -new_x)
    roi_y_start = max(0, -new_y)
    roi_x_end = roi_x_start + (x_end - x_start)
    roi_y_end = roi_y_start + (y_end - y_start)
    
    roi_slice = transformed_roi[roi_y_start:roi_y_end, roi_x_start:roi_x_end]
    
    if edge_blend:
        # Create alpha mask with feathered edges
        mask = np.ones((roi_slice.shape[0], roi_slice.shape[1]), dtype=np.float32)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        
        # Blend using mask
        for c in range(3):
            result[y_start:y_end, x_start:x_end, c] = (
                mask * roi_slice[:, :, c] + 
                (1 - mask) * result[y_start:y_end, x_start:x_end, c]
            ).astype(np.uint8)
    else:
        result[y_start:y_end, x_start:x_end] = roi_slice
    
    return result
