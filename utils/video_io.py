"""
Video I/O utilities for Project Antigravity.
Common functions for reading, writing, and processing video files.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Generator, Optional
from moviepy import VideoFileClip, concatenate_videoclips, AudioFileClip


class VideoReader:
    """Handles video reading operations."""
    
    def __init__(self, video_path: str):
        self.video_path = Path(video_path)
        self.cap = cv2.VideoCapture(str(video_path))
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.frame_count / self.fps if self.fps > 0 else 0
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read next frame. Returns (success, frame)."""
        return self.cap.read()
    
    def get_frames(self) -> Generator[np.ndarray, None, None]:
        """Generator to yield all frames."""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame
    
    def get_frame_at_time(self, time_sec: float) -> Optional[np.ndarray]:
        """Get frame at specific time (in seconds)."""
        frame_num = int(time_sec * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.cap.read()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset
        return frame if ret else None
    
    def get_frame_at_index(self, frame_idx: int) -> Optional[np.ndarray]:
        """Get frame at specific index."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset
        return frame if ret else None
    
    def release(self):
        """Release video capture."""
        self.cap.release()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class VideoWriter:
    """Handles video writing operations."""
    
    def __init__(self, output_path: str, fps: float, width: int, height: int, 
                 codec: str = 'avc1'):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        # Fallback to mp4v if avc1 not available
        if not self.writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        if not self.writer.isOpened():
            raise ValueError(f"Cannot open video writer for: {output_path}")
    
    def write_frame(self, frame: np.ndarray):
        """Write a frame to video."""
        self.writer.write(frame)
    
    def release(self):
        """Release video writer."""
        self.writer.release()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


def extract_audio(video_path: str, output_audio_path: str) -> str:
    """Extract audio from video file."""
    video = VideoFileClip(video_path)
    if video.audio is None:
        video.close()
        raise ValueError("Video has no audio track")
    video.audio.write_audiofile(output_audio_path, logger=None)
    video.close()
    return output_audio_path


def extract_clip(video_path: str, output_path: str, start_time: float, end_time: float):
    """Extract a subclip from video."""
    video = VideoFileClip(video_path)
    # Ensure end_time is strictly less than duration
    actual_end = min(end_time, video.duration - 0.001)
    if actual_end <= start_time:
        actual_end = video.duration
    clip = video.subclipped(start_time, actual_end)
    clip.write_videofile(output_path, logger=None, codec='libx264', audio_codec='aac')
    clip.close()
    video.close()


def get_video_info(video_path: str) -> dict:
    """Get video metadata."""
    cap = cv2.VideoCapture(video_path)
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    cap.release()
    return info


def resize_frame(frame: np.ndarray, target_width: int = None, target_height: int = None,
                 keep_aspect: bool = True) -> np.ndarray:
    """Resize frame with optional aspect ratio preservation."""
    if keep_aspect and (target_width or target_height):
        h, w = frame.shape[:2]
        if target_width and target_height:
            # Fit within bounds
            scale = min(target_width / w, target_height / h)
        elif target_width:
            scale = target_width / w
        else:
            scale = target_height / h
        new_w, new_h = int(w * scale), int(h * scale)
    else:
        new_w, new_h = target_width or frame.shape[1], target_height or frame.shape[0]
    
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def apply_gaussian_blur_edges(roi: np.ndarray, mask: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Apply Gaussian blur to edges of ROI for smooth blending."""
    # Create feathered mask
    feathered = cv2.GaussianBlur(mask.astype(np.float32), (kernel_size, kernel_size), 0)
    feathered = feathered / feathered.max()
    return feathered


def overlay_on_frame(frame: np.ndarray, roi: np.ndarray, x: int, y: int, 
                     blend: bool = True) -> np.ndarray:
    """Overlay ROI onto frame at position (x, y)."""
    h, w = roi.shape[:2]
    frame_h, frame_w = frame.shape[:2]
    
    # Ensure within bounds
    x = max(0, x)
    y = max(0, y)
    x_end = min(x + w, frame_w)
    y_end = min(y + h, frame_h)
    
    roi_w = x_end - x
    roi_h = y_end - y
    
    if roi_w <= 0 or roi_h <= 0:
        return frame
    
    roi_cropped = roi[:roi_h, :roi_w]
    
    if blend and roi_cropped.shape[2] == 4:  # Has alpha channel
        alpha = roi_cropped[:, :, 3:4] / 255.0
        frame[y:y_end, x:x_end] = (1 - alpha) * frame[y:y_end, x:x_end] + alpha * roi_cropped[:, :, :3]
    else:
        frame[y:y_end, x:x_end] = roi_cropped[:, :, :3] if roi_cropped.shape[2] == 4 else roi_cropped
    
    return frame


def create_video_from_frames(frames: List[np.ndarray], output_path: str, fps: float):
    """Create video from list of frames."""
    if not frames:
        raise ValueError("No frames provided")
    
    height, width = frames[0].shape[:2]
    
    with VideoWriter(output_path, fps, width, height) as writer:
        for frame in frames:
            writer.write_frame(frame)


def split_video_into_clips(video_path: str, output_dir: str, clip_duration: float = 3.0) -> List[str]:
    """Split video into clips of specified duration."""
    info = get_video_info(video_path)
    duration = info['duration']
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    clip_paths = []
    clip_idx = 0
    
    for start in np.arange(0, duration, clip_duration):
        end = min(start + clip_duration, duration)
        if end - start < 1.0:  # Skip clips shorter than 1 second
            continue
        
        output_path = output_dir / f"clip_{clip_idx:04d}.mp4"
        extract_clip(video_path, str(output_path), start, end)
        clip_paths.append(str(output_path))
        clip_idx += 1
    
    return clip_paths


def concatenate_videos(video_paths: List[str], output_path: str):
    """Concatenate multiple videos into one."""
    clips = [VideoFileClip(p) for p in video_paths]
    final = concatenate_videoclips(clips)
    final.write_videofile(output_path, logger=None, codec='libx264', audio_codec='aac', ffmpeg_params=['-pix_fmt', 'yuv420p'])
    
    for clip in clips:
        clip.close()
    final.close()
