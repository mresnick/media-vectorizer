"""
Test media file generator for integration testing.

This module provides utilities to generate test video files
and other media content for testing purposes.
"""

import os
import tempfile
import numpy as np
from typing import Tuple, Optional
from pathlib import Path

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class TestVideoGenerator:
    """Generator for test video files."""

    @staticmethod
    def create_simple_video(
        output_path: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        duration_seconds: int = 3,
        format_fourcc: str = 'mp4v'
    ) -> str:
        """
        Create a simple test video file with varying visual content.
        
        Args:
            output_path: Path where the video file will be saved
            width: Video width in pixels
            height: Video height in pixels
            fps: Frames per second
            duration_seconds: Video duration in seconds
            format_fourcc: Video codec fourcc code
            
        Returns:
            Path to the created video file
            
        Raises:
            ImportError: If OpenCV is not available
            ValueError: If invalid parameters are provided
        """
        if not CV2_AVAILABLE:
            raise ImportError("OpenCV (cv2) is required for video generation")
        
        if duration_seconds <= 0:
            raise ValueError("Duration must be positive")
        if fps <= 0:
            raise ValueError("FPS must be positive")
        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be positive")
        
        total_frames = fps * duration_seconds
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*format_fourcc)
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            raise RuntimeError(f"Failed to create video writer for {output_path}")
        
        try:
            for frame_num in range(total_frames):
                frame = TestVideoGenerator._generate_frame(
                    frame_num, total_frames, width, height
                )
                out.write(frame)
        finally:
            out.release()
        
        # Verify the video was created successfully
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError(f"Failed to create video file: {output_path}")
        
        return output_path

    @staticmethod
    def _generate_frame(
        frame_num: int, 
        total_frames: int, 
        width: int, 
        height: int
    ) -> np.ndarray:
        """
        Generate a single video frame with visual variation.
        
        Args:
            frame_num: Current frame number (0-based)
            total_frames: Total number of frames in video
            width: Frame width
            height: Frame height
            
        Returns:
            BGR frame as numpy array
        """
        # Create base frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Calculate progress through video (0 to 1)
        progress = frame_num / max(1, total_frames - 1)
        
        # Generate changing background color
        red = int(255 * (1 - progress))
        green = int(255 * progress)
        blue = int(128 * abs(np.sin(progress * np.pi * 2)))
        
        frame[:, :] = [blue, green, red]  # BGR format
        
        # Add moving rectangle to create scene changes
        rect_width = 100
        rect_height = 100
        rect_x = int(progress * (width - rect_width))
        rect_y = height // 2 - rect_height // 2
        
        cv2.rectangle(
            frame, 
            (rect_x, rect_y), 
            (rect_x + rect_width, rect_y + rect_height), 
            (255, 255, 255), 
            -1
        )
        
        # Add frame number text
        text = f"Frame {frame_num:03d}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        thickness = 2
        text_color = (0, 0, 0)  # Black text
        
        # Get text size to center it
        (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
        text_x = (width - text_width) // 2
        text_y = 50
        
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, text_color, thickness)
        
        # Add timestamp
        timestamp_text = f"Time: {frame_num/30:.1f}s"
        cv2.putText(
            frame, 
            timestamp_text, 
            (10, height - 20), 
            font, 
            0.7, 
            (255, 255, 255), 
            2
        )
        
        return frame

    @staticmethod
    def create_scene_change_video(
        output_path: str,
        scene_duration: float = 1.0,
        num_scenes: int = 3,
        width: int = 640,
        height: int = 480,
        fps: int = 30
    ) -> str:
        """
        Create a video with distinct scene changes for testing scene detection.
        
        Args:
            output_path: Path where the video file will be saved
            scene_duration: Duration of each scene in seconds
            num_scenes: Number of distinct scenes
            width: Video width in pixels
            height: Video height in pixels
            fps: Frames per second
            
        Returns:
            Path to the created video file
        """
        if not CV2_AVAILABLE:
            raise ImportError("OpenCV (cv2) is required for video generation")
        
        total_duration = scene_duration * num_scenes
        total_frames = int(fps * total_duration)
        frames_per_scene = int(fps * scene_duration)
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            raise RuntimeError(f"Failed to create video writer for {output_path}")
        
        try:
            for frame_num in range(total_frames):
                scene_num = frame_num // frames_per_scene
                frame_in_scene = frame_num % frames_per_scene
                
                frame = TestVideoGenerator._generate_scene_frame(
                    scene_num, frame_in_scene, frames_per_scene, width, height
                )
                out.write(frame)
        finally:
            out.release()
        
        return output_path

    @staticmethod
    def _generate_scene_frame(
        scene_num: int,
        frame_in_scene: int,
        frames_per_scene: int,
        width: int,
        height: int
    ) -> np.ndarray:
        """Generate a frame for a specific scene with distinct visual characteristics."""
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Define distinct color schemes for each scene
        color_schemes = [
            (255, 100, 100),  # Reddish scene
            (100, 255, 100),  # Greenish scene
            (100, 100, 255),  # Blueish scene
            (255, 255, 100),  # Yellowish scene
            (255, 100, 255),  # Magenta scene
        ]
        
        scene_color = color_schemes[scene_num % len(color_schemes)]
        frame[:, :] = scene_color
        
        # Add scene-specific elements
        if scene_num == 0:
            # Scene 0: Circles
            center = (width // 2, height // 2)
            radius = 50 + int(20 * np.sin(frame_in_scene * 0.1))
            cv2.circle(frame, center, radius, (255, 255, 255), -1)
        elif scene_num == 1:
            # Scene 1: Rectangles
            rect_size = 80 + int(20 * np.cos(frame_in_scene * 0.1))
            rect_x = (width - rect_size) // 2
            rect_y = (height - rect_size) // 2
            cv2.rectangle(frame, (rect_x, rect_y), (rect_x + rect_size, rect_y + rect_size), (0, 0, 0), -1)
        else:
            # Scene 2+: Lines
            num_lines = 5 + scene_num
            for i in range(num_lines):
                y = int(height * (i + 1) / (num_lines + 1))
                cv2.line(frame, (0, y), (width, y), (255, 255, 255), 3)
        
        # Add scene label
        text = f"Scene {scene_num + 1}"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        return frame


# Convenience functions for common test scenarios
def create_temp_test_video(duration: int = 3) -> str:
    """Create a temporary test video file."""
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, "test_video.mp4")
    return TestVideoGenerator.create_simple_video(
        video_path, duration_seconds=duration
    )


def create_temp_scene_video(num_scenes: int = 3) -> str:
    """Create a temporary test video with scene changes."""
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, "scene_test_video.mp4")
    return TestVideoGenerator.create_scene_change_video(
        video_path, num_scenes=num_scenes
    )