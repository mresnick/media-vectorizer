"""Test fixtures for processor unit tests."""

import os
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any
from unittest.mock import Mock, patch
import pytest

# Handle optional dependencies gracefully
try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    cv2 = None
    np = None
    HAS_CV2 = False

from src.processors.config import ProcessingConfig, VideoConfig, SubtitleConfig, MediaScannerConfig


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_video_path(temp_dir):
    """Create a sample video file for testing."""
    video_path = Path(temp_dir) / "sample_video.mp4"
    
    if HAS_CV2:
        # Create a simple test video using OpenCV
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
        
        # Create 150 frames (5 seconds at 30fps)
        for i in range(150):
            # Create a frame with changing color
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:, :] = [i % 255, (i * 2) % 255, (i * 3) % 255]
            
            # Add some text to make frames distinguishable
            cv2.putText(frame, f"Frame {i}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            out.write(frame)
        
        out.release()
    else:
        # Create a dummy video file for testing without OpenCV
        video_path.write_bytes(b'\x00\x00\x00\x20ftypmp42' + b'\x00' * 1000)
    
    return str(video_path)


@pytest.fixture
def sample_srt_content():
    """Sample SRT subtitle content."""
    return """1
00:00:01,000 --> 00:00:03,000
PICARD: Make it so.

2
00:00:04,500 --> 00:00:07,200
DATA: Captain, I am detecting unusual readings.

3
00:00:08,000 --> 00:00:11,500
WORF: Shields up! Red alert!

4
00:00:12,000 --> 00:00:15,000
[Bridge alarm sounds]
"""


@pytest.fixture
def sample_vtt_content():
    """Sample VTT subtitle content."""
    return """WEBVTT

00:00:01.000 --> 00:00:03.000
PICARD: Make it so.

00:00:04.500 --> 00:00:07.200
DATA: Captain, I am detecting unusual readings.

00:00:08.000 --> 00:00:11.500
WORF: Shields up! Red alert!

00:00:12.000 --> 00:00:15.000
[Bridge alarm sounds]
"""


@pytest.fixture
def sample_srt_file(temp_dir, sample_srt_content):
    """Create a sample SRT file."""
    srt_path = Path(temp_dir) / "sample.srt"
    srt_path.write_text(sample_srt_content, encoding='utf-8')
    return str(srt_path)


@pytest.fixture
def sample_vtt_file(temp_dir, sample_vtt_content):
    """Create a sample VTT file."""
    vtt_path = Path(temp_dir) / "sample.vtt"
    vtt_path.write_text(sample_vtt_content, encoding='utf-8')
    return str(vtt_path)


@pytest.fixture
def media_directory_structure(temp_dir):
    """Create a sample media directory structure."""
    base_path = Path(temp_dir)
    
    # Create directory structure
    series_dirs = [
        "Star Trek TNG/Season 01",
        "Star Trek TNG/Season 02",
        "Star Trek DS9/Season 01",
        "Movies/Action",
        "Movies/Sci-Fi",
    ]
    
    for dir_path in series_dirs:
        (base_path / dir_path).mkdir(parents=True, exist_ok=True)
    
    # Create sample media files
    media_files = [
        "Star Trek TNG/Season 01/Star.Trek.TNG.S01E01.Encounter.at.Farpoint.mkv",
        "Star Trek TNG/Season 01/Star.Trek.TNG.S01E02.The.Naked.Now.mp4",
        "Star Trek TNG/Season 02/Star.Trek.TNG.S02E01.The.Child.avi",
        "Star Trek DS9/Season 01/Star.Trek.DS9.S01E01.Emissary.mkv",
        "Movies/Action/Die Hard (1988).mp4",
        "Movies/Sci-Fi/Blade Runner (1982).mkv",
        "sample.txt",  # Non-media file
        ".hidden_file.mp4",  # Hidden file
    ]
    
    for file_path in media_files:
        full_path = base_path / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create dummy file content
        if file_path.endswith(('.mkv', '.mp4', '.avi')):
            # Create minimal video file content
            full_path.write_bytes(b'\x00\x00\x00\x20ftypmp42' + b'\x00' * 100)
        else:
            full_path.write_text("dummy content")
    
    return str(base_path)


@pytest.fixture
def video_config():
    """Create test video configuration."""
    return VideoConfig(
        frame_interval_seconds=2,
        frame_quality=80,
        frame_width=224,
        frame_height=224,
        min_duration_seconds=1,
        max_file_size_mb=100,
        skip_black_frames=True,
        black_frame_threshold=0.1,
    )


@pytest.fixture
def subtitle_config():
    """Create test subtitle configuration."""
    return SubtitleConfig(
        min_text_length=3,
        max_text_length=500,
        enable_speaker_detection=True,
        remove_formatting_tags=True,
        normalize_whitespace=True,
    )


@pytest.fixture
def scanner_config():
    """Create test media scanner configuration."""
    return MediaScannerConfig(
        recursive_scan=True,
        follow_symlinks=False,
        verify_file_integrity=False,  # Disable for faster tests
        skip_hidden_files=True,
    )


@pytest.fixture
def processing_config(video_config, subtitle_config, scanner_config):
    """Create test processing configuration."""
    return ProcessingConfig(
        video=video_config,
        subtitle=subtitle_config,
        scanner=scanner_config,
        batch_size=4,
        max_workers=2,
        enable_progress_tracking=False,  # Disable for tests
        max_retries=1,
        retry_delay_seconds=1,
    )


@pytest.fixture
def mock_ffprobe_metadata():
    """Mock FFprobe metadata response."""
    return {
        "streams": [
            {
                "index": 0,
                "codec_name": "h264",
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30000/1001",
                "duration": "300.0",
            },
            {
                "index": 1,
                "codec_name": "aac",
                "codec_type": "audio",
            },
            {
                "index": 2,
                "codec_name": "subrip",
                "codec_type": "subtitle",
                "tags": {
                    "language": "eng",
                    "title": "English"
                },
                "disposition": {
                    "default": 1
                }
            }
        ],
        "format": {
            "duration": "300.0",
            "size": "104857600",
            "bit_rate": "2796202",
            "format_name": "matroska,webm"
        }
    }


@pytest.fixture
def mock_subprocess_run():
    """Mock subprocess.run for FFmpeg/FFprobe commands."""
    with patch('subprocess.run') as mock_run:
        # Default successful response
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = ""
        mock_run.return_value.stderr = ""
        yield mock_run


@pytest.fixture
def mock_cv2_videocapture():
    """Mock OpenCV VideoCapture for testing."""
    with patch('cv2.VideoCapture') as mock_cap_class:
        mock_cap = Mock()
        mock_cap_class.return_value = mock_cap
        
        # Configure mock to simulate successful video reading
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 30.0  # FPS
        mock_cap.set.return_value = True
        
        # Create sample frame data
        if HAS_CV2:
            sample_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            sample_frame[:, :] = [100, 150, 200]  # Non-black frame
        else:
            # Mock frame data when numpy is not available
            sample_frame = Mock()
            sample_frame.shape = (480, 640, 3)
        
        mock_cap.read.return_value = (True, sample_frame)
        
        yield mock_cap


@pytest.fixture
def mock_video_metadata():
    """Mock video metadata for testing."""
    from src.processors.video_processor import VideoMetadata
    
    return VideoMetadata(
        duration_ms=300000,  # 5 minutes
        width=1920,
        height=1080,
        fps=29.97,
        codec="h264",
        file_size_bytes=104857600,  # 100MB
        bitrate=2796202,
        format_name="matroska",
    )


@pytest.fixture
def sample_dialogue_entries():
    """Sample dialogue entries for testing."""
    from src.processors.subtitle_processor import DialogueEntry
    
    return [
        DialogueEntry(
            start_time_ms=1000,
            end_time_ms=3000,
            text="PICARD: Make it so.",
            speaker="PICARD",
            confidence=0.8,
        ),
        DialogueEntry(
            start_time_ms=4500,
            end_time_ms=7200,
            text="DATA: Captain, I am detecting unusual readings.",
            speaker="DATA",
            confidence=0.8,
        ),
        DialogueEntry(
            start_time_ms=8000,
            end_time_ms=11500,
            text="WORF: Shields up! Red alert!",
            speaker="WORF",
            confidence=0.8,
        ),
        DialogueEntry(
            start_time_ms=12000,
            end_time_ms=15000,
            text="[Bridge alarm sounds]",
            speaker=None,
            confidence=None,
        ),
    ]


@pytest.fixture
def sample_media_files():
    """Sample media files for testing."""
    from src.processors.media_scanner import MediaFile
    from datetime import datetime
    
    now = datetime.now()
    
    return [
        MediaFile(
            file_path="/media/Star Trek TNG/Season 01/Star.Trek.TNG.S01E01.Encounter.at.Farpoint.mkv",
            file_size_bytes=1073741824,  # 1GB
            created_at=now,
            modified_at=now,
            series_name="Star Trek TNG",
            season=1,
            episode=1,
            title="Encounter at Farpoint",
        ),
        MediaFile(
            file_path="/media/Star Trek TNG/Season 01/Star.Trek.TNG.S01E02.The.Naked.Now.mp4",
            file_size_bytes=536870912,  # 512MB
            created_at=now,
            modified_at=now,
            series_name="Star Trek TNG",
            season=1,
            episode=2,
            title="The Naked Now",
        ),
        MediaFile(
            file_path="/media/Movies/Die Hard (1988).mp4",
            file_size_bytes=2147483648,  # 2GB
            created_at=now,
            modified_at=now,
            series_name=None,
            season=None,
            episode=None,
            title="Die Hard",
            year=1988,
        ),
    ]


@pytest.fixture(autouse=True)
def setup_test_logging():
    """Setup logging for tests."""
    import logging
    logging.getLogger().setLevel(logging.DEBUG)


@pytest.fixture
def mock_file_operations():
    """Mock file operations for testing."""
    with patch('pathlib.Path.exists') as mock_exists, \
         patch('pathlib.Path.is_file') as mock_is_file, \
         patch('pathlib.Path.stat') as mock_stat, \
         patch('os.access') as mock_access:
        
        # Default to successful file operations
        mock_exists.return_value = True
        mock_is_file.return_value = True
        mock_access.return_value = True
        
        # Mock file stats
        mock_stat_obj = Mock()
        mock_stat_obj.st_size = 1024 * 1024  # 1MB
        mock_stat_obj.st_ctime = 1640995200  # 2022-01-01
        mock_stat_obj.st_mtime = 1640995200
        mock_stat.return_value = mock_stat_obj
        
        yield {
            'exists': mock_exists,
            'is_file': mock_is_file,
            'stat': mock_stat,
            'access': mock_access,
        }