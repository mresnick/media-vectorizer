"""Scene detection module for Media Vectorizer using PySceneDetect.

This module provides scene detection capabilities using the PySceneDetect library,
which offers robust and well-tested scene detection algorithms.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass

from scenedetect import detect, ContentDetector, ThresholdDetector
from scenedetect.detectors import AdaptiveDetector, HistogramDetector
from scenedetect.scene_manager import SceneManager
from scenedetect.video_manager import VideoManager
from scenedetect.stats_manager import StatsManager

from src.processors.config import processing_config
from src.processors.exceptions import VideoProcessingError
from src.utils.logging import LoggerMixin

# Avoid circular import - only import for type hints
if TYPE_CHECKING:
    from src.processors.video_processor import FrameInfo


@dataclass
class SceneInfo:
    """Container for scene information and metadata."""
    scene_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int
    frame_indices: List[int]  # Indices of frames in this scene
    representative_frame_index: int  # Index of most representative frame
    scene_type: Optional[str] = None
    confidence_score: float = 1.0
    
    @property
    def duration_ms(self) -> int:
        """Get scene duration in milliseconds."""
        return self.end_timestamp_ms - self.start_timestamp_ms
    
    @property
    def duration_seconds(self) -> float:
        """Get scene duration in seconds."""
        return self.duration_ms / 1000.0
    
    @property
    def frame_count(self) -> int:
        """Get number of frames in this scene."""
        return len(self.frame_indices)
    
    def to_dict(self) -> Dict:
        """Convert scene info to dictionary."""
        return {
            "scene_id": self.scene_id,
            "start_timestamp_ms": self.start_timestamp_ms,
            "end_timestamp_ms": self.end_timestamp_ms,
            "duration_ms": self.duration_ms,
            "duration_seconds": self.duration_seconds,
            "frame_count": self.frame_count,
            "representative_frame_index": self.representative_frame_index,
            "scene_type": self.scene_type,
            "confidence_score": self.confidence_score
        }


class SceneDetectionConfig:
    """Configuration for scene detection using PySceneDetect."""
    
    def __init__(self):
        # Scene detection method - adaptive is now the default for better results
        self.detection_method: str = "adaptive"  # "adaptive", "content", "threshold", or "histogram"
        
        # Adaptive detection settings (for AdaptiveDetector) - Recommended
        self.adaptive_threshold: float = 3.0  # Higher = fewer scenes
        self.min_scene_length_seconds: float = 2.0  # Increased minimum scene length
        self.min_content_val: float = 15.0  # Minimum content change threshold
        self.window_width: int = 2  # Analysis window size
        
        # Content detection settings (for ContentDetector) - Fallback
        self.content_threshold: float = 40.0  # Increased from 30.0 for fewer false positives
        
        # Threshold detection settings (for ThresholdDetector)
        self.threshold_value: float = 12.0  # Threshold for fade detection
        
        # Histogram detection settings (for HistogramDetector)
        self.histogram_threshold: float = 0.3  # Color histogram threshold
        self.histogram_bins: int = 64  # Number of histogram bins
        
        # Processing settings
        self.downsample_factor: int = 1  # Frame downsampling (1 = no downsampling)
        self.save_stats: bool = False  # Save detection statistics
        
        # Post-processing
        self.merge_short_scenes: bool = True
        self.max_scene_duration_seconds: float = 600.0  # 10 minutes max per scene


class SceneDetector(LoggerMixin):
    """Scene detection processor using PySceneDetect library."""
    
    def __init__(self, config: Optional[SceneDetectionConfig] = None):
        """Initialize scene detector.
        
        Args:
            config: Scene detection configuration
        """
        self.config = config or SceneDetectionConfig()
        self.logger.debug(f"SceneDetector initialized: {self.config.detection_method} method, "
                         f"adaptive_threshold={self.config.adaptive_threshold}, "
                         f"min_scene_length={self.config.min_scene_length_seconds}s")
    
    def detect_scenes(
        self,
        video_path: str,
        frames: Optional[List] = None
    ) -> List[SceneInfo]:
        """Detect scenes from video file using PySceneDetect.
        
        Args:
            video_path: Path to the video file
            frames: Optional list of extracted frames for mapping
            
        Returns:
            List of detected scenes
            
        Raises:
            VideoProcessingError: If scene detection fails
        """
        self.logger.info(f"Starting scene detection: {self.config.detection_method} method, "
                        f"threshold={self.config.adaptive_threshold if self.config.detection_method == 'adaptive' else self.config.content_threshold}, "
                        f"min_scene={self.config.min_scene_length_seconds}s")
        start_time = time.time()
        
        try:
            # Use PySceneDetect's simple detect function
            scene_list = self._detect_scenes_with_pyscenedetect(video_path)
            
            # Convert PySceneDetect results to our SceneInfo format
            scenes = self._convert_to_scene_info(scene_list, frames)
            
            # Post-process scenes
            scenes = self._post_process_scenes(scenes, frames)
            
            detection_time = time.time() - start_time
            raw_scenes = len(scene_list) if scene_list else 0
            final_scenes = len(scenes)
            if raw_scenes != final_scenes:
                self.logger.info(
                    f"Scene detection completed: {raw_scenes} raw → {final_scenes} final scenes "
                    f"({final_scenes-raw_scenes:+d}) in {detection_time:.2f}s"
                )
            else:
                self.logger.info(
                    f"Scene detection completed: {final_scenes} scenes detected "
                    f"in {detection_time:.2f}s"
                )
            
            return scenes
            
        except Exception as e:
            self.logger.error(f"Scene detection failed: {e}")
            raise VideoProcessingError(f"Scene detection failed: {e}")
    
    def _detect_scenes_with_pyscenedetect(self, video_path: str) -> List:
        """Use PySceneDetect to detect scenes."""
        try:
            # Try the simple detect function first (most robust)
            self.logger.info(f"Attempting PySceneDetect {self.config.detection_method} detect on: {video_path}")
            
            from scenedetect import detect
            
            # Create detector based on configured method
            detector = self._create_detector()
            
            # Use simple detect function
            scene_list = detect(video_path, detector, show_progress=True)
            
            if scene_list:
                self.logger.debug(f"PySceneDetect raw detection: {len(scene_list)} scenes")
                return scene_list
            else:
                self.logger.warning("PySceneDetect returned empty scene list, trying manual approach")
                return self._detect_scenes_manual_pyscenedetect(video_path, detector)
                
        except Exception as e:
            self.logger.warning(f"PySceneDetect {self.config.detection_method} detect failed: {e}")
            
            # Try manual approach as backup
            try:
                detector = self._create_detector()
                return self._detect_scenes_manual_pyscenedetect(video_path, detector)
            except Exception as e2:
                self.logger.warning(f"PySceneDetect manual approach also failed: {e2}")
                self.logger.info(f"Using fallback scene detection for video: {video_path}")
                return self._create_fallback_scene(video_path)
    
    def _create_detector(self):
        """Create the appropriate scene detector based on configuration."""
        if self.config.detection_method == "adaptive":
            return AdaptiveDetector(
                adaptive_threshold=self.config.adaptive_threshold,
                min_scene_len=self.config.min_scene_length_seconds,
                window_width=self.config.window_width,
                min_content_val=self.config.min_content_val
            )
        elif self.config.detection_method == "histogram":
            return HistogramDetector(
                threshold=self.config.histogram_threshold,
                bins=self.config.histogram_bins
            )
        elif self.config.detection_method == "threshold":
            return ThresholdDetector(threshold=self.config.threshold_value)
        else:  # content (fallback)
            return ContentDetector(threshold=self.config.content_threshold)
    
    def _detect_scenes_manual_pyscenedetect(self, video_path: str, detector) -> List:
        """Manual PySceneDetect detection as fallback."""
        try:
            from scenedetect import VideoManager, SceneManager
            
            # Initialize video and scene managers with safer parameters
            video_manager = VideoManager([video_path])
            scene_manager = SceneManager()
            scene_manager.add_detector(detector)
            
            # Start video manager with explicit downscale to reduce processing load
            video_manager.set_downscale_factor(2)  # Downscale by factor of 2 to reduce memory issues
            video_manager.start()
            
            try:
                # Get video properties safely to avoid potential slice issues
                base_timecode = video_manager.get_base_timecode()
                fps = video_manager.get_framerate()
                
                # Safely get frame count - handle potential numpy array indexing issues
                if hasattr(base_timecode, 'get_frames'):
                    total_frames = int(base_timecode.get_frames())
                else:
                    # Fallback: estimate from duration if available
                    duration = video_manager.get_duration()
                    total_frames = int(duration.get_seconds() * fps) if duration else 0
                
                self.logger.debug(f"Video has {total_frames} frames at {fps} fps")
                
                # Detect scenes manually with chunked processing
                # Use show_progress=False to avoid potential terminal issues in Docker
                scene_manager.detect_scenes(frame_source=video_manager, show_progress=False)
                scene_list = scene_manager.get_scene_list()
                
                self.logger.debug(f"Manual PySceneDetect found {len(scene_list)} scenes")
                
            finally:
                # Always clean up video manager
                try:
                    video_manager.release()
                except Exception as cleanup_error:
                    self.logger.debug(f"Error during video manager cleanup: {cleanup_error}")
            
            return scene_list if scene_list else []
            
        except Exception as e:
            self.logger.warning(f"Manual PySceneDetect failed: {e}")
            import traceback
            self.logger.debug(f"Manual PySceneDetect traceback: {traceback.format_exc()}")
            # Return fallback scene
            return self._create_fallback_scene(video_path)
    
    def _create_fallback_scene(self, video_path: str) -> List:
        """Create a fallback scene based on video duration."""
        try:
            # Try to get video duration using OpenCV
            import cv2
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                duration = frame_count / fps if fps > 0 else 60.0
                cap.release()
                
                # Create multiple scenes based on video duration
                # Break long videos into 10-minute segments for better organization
                max_scene_duration = 600.0  # 10 minutes
                scenes = []
                current_start = 0.0
                
                while current_start < duration:
                    scene_end = min(current_start + max_scene_duration, duration)
                    scenes.append((current_start, scene_end))
                    current_start = scene_end
                
                self.logger.info(f"Created {len(scenes)} fallback scenes based on video duration ({duration:.1f}s)")
                return scenes
            else:
                # Default fallback scene
                self.logger.warning(f"Could not open video {video_path}, using default scene")
                return [(0.0, 60.0)]
                
        except Exception as e:
            self.logger.warning(f"Error creating fallback scene: {e}")
            return [(0.0, 60.0)]
    
    def _convert_to_scene_info(
        self,
        scene_list: List,
        frames: Optional[List] = None
    ) -> List[SceneInfo]:
        """Convert PySceneDetect results to SceneInfo objects."""
        scenes = []
        
        for i, scene in enumerate(scene_list):
            try:
                # Handle different PySceneDetect result formats
                if hasattr(scene, 'start_time') and hasattr(scene, 'end_time'):
                    # FrameTimecode objects - use get_seconds() method
                    try:
                        start_seconds = float(scene.start_time.get_seconds())
                        end_seconds = float(scene.end_time.get_seconds())
                        start_ms = int(start_seconds * 1000)
                        end_ms = int(end_seconds * 1000)
                    except Exception as tc_error:
                        self.logger.warning(f"FrameTimecode conversion error for scene {i}: {tc_error}")
                        continue
                elif isinstance(scene, tuple) and len(scene) == 2:
                    # Tuple format (start_seconds, end_seconds) or (start_timecode, end_timecode)
                    try:
                        # Try to get seconds from timecode objects if they have get_seconds method
                        if hasattr(scene[0], 'get_seconds') and hasattr(scene[1], 'get_seconds'):
                            start_seconds = float(scene[0].get_seconds())
                            end_seconds = float(scene[1].get_seconds())
                        else:
                            # Assume direct float values
                            start_seconds = float(scene[0])
                            end_seconds = float(scene[1])
                        
                        start_ms = int(start_seconds * 1000)
                        end_ms = int(end_seconds * 1000)
                    except (ValueError, AttributeError) as conv_error:
                        self.logger.warning(f"Scene tuple conversion error for scene {i}: {conv_error}")
                        continue
                else:
                    self.logger.warning(f"Unexpected scene format: {type(scene)} - {scene}")
                    continue
                
                # Find frames that belong to this scene
                frame_indices = []
                representative_frame_index = 0
                
                if frames:
                    for idx, frame in enumerate(frames):
                        if start_ms <= frame.timestamp_ms <= end_ms:
                            frame_indices.append(idx)
                    
                    # Choose representative frame (middle of the scene)
                    if frame_indices:
                        representative_frame_index = frame_indices[len(frame_indices) // 2]
                
                scenes.append(SceneInfo(
                    scene_id=f"scene_{i}",
                    start_timestamp_ms=start_ms,
                    end_timestamp_ms=end_ms,
                    frame_indices=frame_indices,
                    representative_frame_index=representative_frame_index,
                    confidence_score=1.0
                ))
                
            except Exception as e:
                self.logger.warning(f"Failed to process scene {i}: {e}")
                continue
        
        return scenes
    
    def _post_process_scenes(self, scenes: List[SceneInfo], frames: Optional[List] = None) -> List[SceneInfo]:
        """Post-process detected scenes to improve quality."""
        if not scenes:
            return scenes
        
        processed_scenes = []
        
        for scene in scenes:
            # Skip scenes that are too short (less than min_scene_length)
            if scene.duration_seconds < self.config.min_scene_length_seconds:
                self.logger.debug(f"Skipping short scene {scene.scene_id}: {scene.duration_seconds}s")
                continue
            
            # Split scenes that are too long
            if scene.duration_seconds > self.config.max_scene_duration_seconds:
                split_scenes = self._split_long_scene(scene, frames)
                processed_scenes.extend(split_scenes)
            else:
                processed_scenes.append(scene)
        
        # Merge adjacent short scenes if configured
        if self.config.merge_short_scenes:
            processed_scenes = self._merge_short_adjacent_scenes(processed_scenes)
        
        # Reassign scene IDs
        for i, scene in enumerate(processed_scenes):
            scene.scene_id = f"scene_{i}"
        
        return processed_scenes
    
    def _split_long_scene(self, scene: SceneInfo, frames: Optional[List] = None) -> List[SceneInfo]:
        """Split a scene that's too long into smaller segments."""
        segments = []
        segment_duration_ms = int(self.config.max_scene_duration_seconds * 1000)
        
        current_start = scene.start_timestamp_ms
        segment_index = 0
        
        while current_start < scene.end_timestamp_ms:
            current_end = min(
                current_start + segment_duration_ms,
                scene.end_timestamp_ms
            )
            
            # Find frames for this segment
            # Note: frame_indices contains actual frame indices, not timestamps
            # We need to map back to frames to get their actual timestamps
            segment_frame_indices = []
            if frames:
                for frame_idx in scene.frame_indices:
                    if frame_idx < len(frames):
                        frame_timestamp = frames[frame_idx].timestamp_ms
                        if current_start <= frame_timestamp <= current_end:
                            segment_frame_indices.append(frame_idx)
            else:
                # Fallback: assume indices correspond to timestamp ranges
                # This is less accurate but prevents the slice error
                segment_frame_indices = scene.frame_indices
            
            representative_idx = (
                segment_frame_indices[len(segment_frame_indices) // 2]
                if segment_frame_indices else scene.representative_frame_index
            )
            
            segments.append(SceneInfo(
                scene_id=f"{scene.scene_id}_part_{segment_index}",
                start_timestamp_ms=current_start,
                end_timestamp_ms=current_end,
                frame_indices=segment_frame_indices,
                representative_frame_index=representative_idx,
                scene_type=scene.scene_type,
                confidence_score=scene.confidence_score * 0.8  # Lower confidence for split scenes
            ))
            
            current_start = current_end
            segment_index += 1
        
        return segments
    
    def _merge_short_adjacent_scenes(self, scenes: List[SceneInfo]) -> List[SceneInfo]:
        """Merge adjacent scenes that are both short."""
        if len(scenes) <= 1:
            return scenes
        
        merged_scenes = []
        i = 0
        min_duration = self.config.min_scene_length_seconds * 2  # Merge if both < 2x min
        
        while i < len(scenes):
            current_scene = scenes[i]
            
            # Check if we can merge with next scene
            if (i + 1 < len(scenes) and 
                current_scene.duration_seconds < min_duration and
                scenes[i + 1].duration_seconds < min_duration):
                
                next_scene = scenes[i + 1]
                
                # Merge the scenes
                merged_scene = SceneInfo(
                    scene_id=current_scene.scene_id,
                    start_timestamp_ms=current_scene.start_timestamp_ms,
                    end_timestamp_ms=next_scene.end_timestamp_ms,
                    frame_indices=current_scene.frame_indices + next_scene.frame_indices,
                    representative_frame_index=current_scene.representative_frame_index,
                    confidence_score=min(current_scene.confidence_score, next_scene.confidence_score)
                )
                
                merged_scenes.append(merged_scene)
                i += 2  # Skip both scenes
            else:
                merged_scenes.append(current_scene)
                i += 1
        
        return merged_scenes
    
    def get_scene_context(self, timestamp_ms: int, scenes: List[SceneInfo]) -> Optional[SceneInfo]:
        """Get the scene context for a given timestamp.
        
        Args:
            timestamp_ms: Timestamp in milliseconds
            scenes: List of detected scenes
            
        Returns:
            SceneInfo containing the timestamp, or None if not found
        """
        for scene in scenes:
            if scene.start_timestamp_ms <= timestamp_ms <= scene.end_timestamp_ms:
                return scene
        return None
    
    def format_scene_reference(
        self, 
        scene: SceneInfo, 
        episode_title: str = "",
        series_name: str = ""
    ) -> str:
        """Format a scene reference for display.
        
        Args:
            scene: Scene information
            episode_title: Episode title
            series_name: Series name
            
        Returns:
            Formatted scene reference string
        """
        # Convert timestamps to human-readable format
        start_min = scene.start_timestamp_ms // 60000
        start_sec = (scene.start_timestamp_ms % 60000) // 1000
        
        end_min = scene.end_timestamp_ms // 60000
        end_sec = (scene.end_timestamp_ms % 60000) // 1000
        
        time_range = f"{start_min}:{start_sec:02d}-{end_min}:{end_sec:02d}"
        
        # Build scene reference
        parts = []
        if scene.scene_type:
            parts.append(f"{scene.scene_type.title()} Scene")
        else:
            parts.append("Scene")
        
        parts.append(f"({time_range})")
        
        if episode_title:
            parts.append(f"in {episode_title}")
        
        if series_name:
            parts.append(f"- {series_name}")
        
        return " ".join(parts)