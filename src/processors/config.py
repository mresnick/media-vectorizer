"""Processing configuration for Media Vectorizer.

This module defines configuration classes and constants for media processing
operations, including supported file formats, processing parameters, and
quality settings.
"""

from pathlib import Path
from typing import Dict, List, Set, Tuple

from pydantic import BaseModel, Field, field_validator

from config.settings import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


class VideoConfig(BaseModel):
    """Video processing configuration."""
    
    # Supported video formats
    supported_extensions: Set[str] = {
        ".mkv", ".mp4", ".avi", ".mov", ".wmv", ".flv", ".m4v", ".webm"
    }
    
    # Frame extraction settings
    frame_interval_seconds: int = Field(
        default=5,
        description="Interval between frame extractions in seconds"
    )
    frame_quality: int = Field(
        default=85,
        ge=1,
        le=100,
        description="JPEG quality for extracted frames (1-100)"
    )
    frame_width: int = Field(
        default=224,
        description="Target width for extracted frames (CLIP input size)"
    )
    frame_height: int = Field(
        default=224,
        description="Target height for extracted frames (CLIP input size)"
    )
    
    # Video validation settings
    min_duration_seconds: int = Field(
        default=60,
        description="Minimum video duration to process (seconds)"
    )
    max_file_size_mb: int = Field(
        default=10000,
        description="Maximum video file size to process (MB)"
    )
    
    # Processing optimization
    skip_black_frames: bool = Field(
        default=True,
        description="Skip frames that are mostly black"
    )
    black_frame_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Threshold for detecting black frames (0.0-1.0)"
    )
    
    # Scene detection settings
    enable_scene_detection: bool = Field(
        default=True,
        description="Enable automatic scene detection"
    )
    scene_detection_method: str = Field(
        default="adaptive",
        description="Scene detection method: 'adaptive', 'content', 'histogram', or 'threshold'"
    )
    scene_content_threshold: float = Field(
        default=40.0,
        description="Content change threshold for scene detection (increased for fewer false positives)"
    )
    scene_adaptive_threshold: float = Field(
        default=3.0,
        description="Adaptive detection threshold (higher = fewer scenes)"
    )
    min_scene_duration_seconds: float = Field(
        default=2.0,
        description="Minimum scene duration in seconds"
    )
    
    @field_validator("supported_extensions")
    @classmethod
    def normalize_extensions(cls, v):
        """Ensure extensions are lowercase and start with dot."""
        return {ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in v}


class SubtitleConfig(BaseModel):
    """Subtitle processing configuration."""
    
    # Supported subtitle formats
    supported_extensions: Set[str] = {".srt", ".vtt", ".ass", ".ssa", ".sub"}
    
    # Text processing settings
    min_text_length: int = Field(
        default=3,
        description="Minimum text length to process"
    )
    max_text_length: int = Field(
        default=1000,
        description="Maximum text length to process"
    )
    
    # Speaker identification
    enable_speaker_detection: bool = Field(
        default=True,
        description="Attempt to identify speakers from subtitle text"
    )
    speaker_patterns: List[str] = Field(
        default=[
            r"^([A-Z][A-Z\s]+):\s*(.+)$",  # "PICARD: Make it so"
            r"^\[([^\]]+)\]\s*(.+)$",      # "[Picard] Make it so"
            r"^-\s*([A-Z][A-Za-z\s]+):\s*(.+)$",  # "- Picard: Make it so"
        ],
        description="Regex patterns for speaker identification"
    )
    
    # Text cleaning
    remove_formatting_tags: bool = Field(
        default=True,
        description="Remove HTML/formatting tags from text"
    )
    normalize_whitespace: bool = Field(
        default=True,
        description="Normalize whitespace in text"
    )
    
    @field_validator("supported_extensions")
    @classmethod
    def normalize_extensions(cls, v):
        """Ensure extensions are lowercase and start with dot."""
        return {ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in v}


class MediaScannerConfig(BaseModel):
    """Media scanner configuration."""
    
    # File scanning settings
    recursive_scan: bool = Field(
        default=True,
        description="Recursively scan subdirectories"
    )
    follow_symlinks: bool = Field(
        default=False,
        description="Follow symbolic links during scanning"
    )
    
    # File validation
    verify_file_integrity: bool = Field(
        default=True,
        description="Verify file integrity during scanning"
    )
    skip_hidden_files: bool = Field(
        default=True,
        description="Skip hidden files and directories"
    )
    
    # Series/episode detection patterns
    series_patterns: List[str] = Field(
        default=[
            r"(?i)(.+?)[\s\._-]+s(\d+)e(\d+)",  # Series S01E01 format
            r"(?i)(.+?)[\s\._-]+(\d+)x(\d+)",   # Series 1x01 format
            r"(?i)(.+?)[\s\._-]+season[\s\._-]*(\d+)[\s\._-]*episode[\s\._-]*(\d+)",
        ],
        description="Regex patterns for series/episode detection"
    )
    
    # Exclusion patterns
    exclude_patterns: List[str] = Field(
        default=[
            r"(?i).*sample.*",
            r"(?i).*trailer.*",
            r"(?i).*preview.*",
            r"(?i).*\.(nfo|txt|jpg|png|gif)$",
        ],
        description="Patterns for files to exclude from processing"
    )


class ProcessingConfig(BaseModel):
    """Main processing configuration combining all sub-configurations."""
    
    # Sub-configurations
    video: VideoConfig = VideoConfig()
    subtitle: SubtitleConfig = SubtitleConfig()
    scanner: MediaScannerConfig = MediaScannerConfig()
    
    # General processing settings
    batch_size: int = Field(
        default=32,
        description="Batch size for processing operations"
    )
    max_workers: int = Field(
        default=4,
        description="Maximum number of worker processes"
    )
    temp_dir: Path = Field(
        default=Path("/tmp/media_vectorizer"),
        description="Temporary directory for processing"
    )
    
    # Progress tracking
    enable_progress_tracking: bool = Field(
        default=True,
        description="Enable progress tracking for long operations"
    )
    progress_update_interval: int = Field(
        default=10,
        description="Progress update interval in seconds"
    )
    
    # Error handling
    max_retries: int = Field(
        default=3,
        description="Maximum number of retries for failed operations"
    )
    retry_delay_seconds: int = Field(
        default=5,
        description="Delay between retries in seconds"
    )
    max_processing_time: int = Field(
        default=300,
        description="Maximum processing time per video in seconds"
    )
    
    # Cleanup settings
    cleanup_temp_files: bool = Field(
        default=True,
        description="Whether to cleanup temporary files after processing"
    )
    
    @field_validator("temp_dir")
    @classmethod
    def ensure_temp_dir_exists(cls, v):
        """Ensure temporary directory exists."""
        path = Path(v)
        path.mkdir(parents=True, exist_ok=True)
        return path


# File format mappings
VIDEO_CODECS: Dict[str, List[str]] = {
    ".mp4": ["h264", "h265", "mpeg4"],
    ".mkv": ["h264", "h265", "vp8", "vp9", "av1"],
    ".avi": ["xvid", "divx", "h264"],
    ".mov": ["h264", "prores", "mjpeg"],
    ".wmv": ["wmv3", "vc1"],
    ".flv": ["h264", "vp6"],
    ".webm": ["vp8", "vp9", "av1"],
}

SUBTITLE_ENCODINGS: List[str] = [
    "utf-8", "utf-16", "latin-1", "cp1252", "iso-8859-1"
]

# Quality presets for different use cases
QUALITY_PRESETS: Dict[str, Dict[str, any]] = {
    "fast": {
        "frame_interval_seconds": 10,
        "frame_quality": 70,
        "skip_black_frames": True,
        "verify_file_integrity": False,
    },
    "balanced": {
        "frame_interval_seconds": 5,
        "frame_quality": 85,
        "skip_black_frames": True,
        "verify_file_integrity": True,
    },
    "high_quality": {
        "frame_interval_seconds": 2,
        "frame_quality": 95,
        "skip_black_frames": False,
        "verify_file_integrity": True,
    },
}

# Default processing configuration instance
processing_config = ProcessingConfig()

# Apply settings from global configuration
if hasattr(settings, 'processing'):
    processing_config.video.frame_interval_seconds = settings.processing.frame_interval
    processing_config.batch_size = settings.processing.batch_size
    processing_config.max_workers = settings.processing.max_workers
    processing_config.temp_dir = Path(settings.processing.frames_path).parent / "temp"

logger.info(f"Processing configuration initialized: {processing_config}")