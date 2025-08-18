"""Unit tests for video processor."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch, call
import pytest
import cv2
import numpy as np

from src.processors.video_processor import VideoProcessor, VideoMetadata, FrameInfo
from src.processors.exceptions import (
    VideoProcessingError,
    VideoExtractionError,
    VideoFormatError,
    ProcessingTimeoutError,
    InsufficientResourcesError,
)


class TestVideoMetadata:
    """Test VideoMetadata class."""
    
    def test_video_metadata_creation(self):
        """Test creating VideoMetadata object."""
        metadata = VideoMetadata(
            duration_ms=300000,
            width=1920,
            height=1080,
            fps=29.97,
            codec="h264",
            file_size_bytes=104857600,
            bitrate=2796202,
            format_name="matroska",
        )
        
        assert metadata.duration_ms == 300000
        assert metadata.duration_seconds == 300.0
        assert metadata.width == 1920
        assert metadata.height == 1080
        assert metadata.fps == 29.97
        assert metadata.codec == "h264"
        assert metadata.file_size_bytes == 104857600
        assert metadata.bitrate == 2796202
        assert metadata.format_name == "matroska"
        assert metadata.aspect_ratio == pytest.approx(1.777, rel=1e-3)
        assert metadata.resolution_string == "1920x1080"
    
    def test_video_metadata_to_dict(self):
        """Test converting VideoMetadata to dictionary."""
        metadata = VideoMetadata(
            duration_ms=300000,
            width=1920,
            height=1080,
            fps=29.97,
            codec="h264",
            file_size_bytes=104857600,
        )
        
        result = metadata.to_dict()
        
        assert result["duration_ms"] == 300000
        assert result["duration_seconds"] == 300.0
        assert result["width"] == 1920
        assert result["height"] == 1080
        assert result["fps"] == 29.97
        assert result["codec"] == "h264"
        assert result["file_size_bytes"] == 104857600
        assert result["aspect_ratio"] == pytest.approx(1.777, rel=1e-3)
        assert result["resolution"] == "1920x1080"


class TestFrameInfo:
    """Test FrameInfo class."""
    
    def test_frame_info_creation(self):
        """Test creating FrameInfo object."""
        frame_info = FrameInfo(
            timestamp_ms=5000,
            frame_path="/path/to/frame.jpg",
            frame_number=10,
            confidence_score=0.95,
        )
        
        assert frame_info.timestamp_ms == 5000
        assert frame_info.timestamp_seconds == 5.0
        assert frame_info.frame_path == "/path/to/frame.jpg"
        assert frame_info.frame_number == 10
        assert frame_info.confidence_score == 0.95
    
    def test_frame_info_to_dict(self):
        """Test converting FrameInfo to dictionary."""
        frame_info = FrameInfo(
            timestamp_ms=5000,
            frame_path="/path/to/frame.jpg",
            frame_number=10,
        )
        
        result = frame_info.to_dict()
        
        assert result["timestamp_ms"] == 5000
        assert result["timestamp_seconds"] == 5.0
        assert result["frame_path"] == "/path/to/frame.jpg"
        assert result["frame_number"] == 10
        assert result["confidence_score"] is None


class TestVideoProcessor:
    """Test VideoProcessor class."""
    
    def test_video_processor_initialization(self, video_config):
        """Test VideoProcessor initialization."""
        processor = VideoProcessor()
        assert processor.config is not None
        
        # Test with custom config
        custom_config = {"frame_interval_seconds": 10}
        processor = VideoProcessor(custom_config)
        assert processor.config.frame_interval_seconds == 10
    
    def test_is_supported_format(self):
        """Test video format support checking."""
        processor = VideoProcessor()
        
        assert processor.is_supported_format("video.mp4")
        assert processor.is_supported_format("video.mkv")
        assert processor.is_supported_format("video.avi")
        assert processor.is_supported_format("VIDEO.MP4")  # Case insensitive
        
        assert not processor.is_supported_format("video.txt")
        assert not processor.is_supported_format("video.doc")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_validate_video_file_success(self, mock_stat, mock_exists):
        """Test successful video file validation."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024 * 1024  # 1MB
        
        # Should not raise exception
        processor.validate_video_file("video.mp4")
    
    @patch('pathlib.Path.exists')
    def test_validate_video_file_not_found(self, mock_exists):
        """Test video file validation with missing file."""
        processor = VideoProcessor()
        mock_exists.return_value = False
        
        with pytest.raises(FileNotFoundError):
            processor.validate_video_file("missing.mp4")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_validate_video_file_unsupported_format(self, mock_stat, mock_exists):
        """Test video file validation with unsupported format."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024 * 1024
        
        with pytest.raises(VideoFormatError):
            processor.validate_video_file("video.txt")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_validate_video_file_too_large(self, mock_stat, mock_exists):
        """Test video file validation with file too large."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        # Set file size larger than max (10000MB default, so use 11000MB)
        mock_stat.return_value.st_size = 11000 * 1024 * 1024
        
        with pytest.raises(InsufficientResourcesError):
            processor.validate_video_file("large_video.mp4")
    
    def test_parse_fps(self):
        """Test FPS parsing from FFprobe format."""
        processor = VideoProcessor()
        
        assert processor._parse_fps("30000/1001") == pytest.approx(29.97, rel=1e-3)
        assert processor._parse_fps("30/1") == 30.0
        assert processor._parse_fps("25") == 25.0
        assert processor._parse_fps("invalid") == 0.0
        assert processor._parse_fps("30/0") == 0.0
    
    def test_is_black_frame(self):
        """Test black frame detection."""
        processor = VideoProcessor()
        
        # Create black frame
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert processor.is_black_frame(black_frame)
        
        # Create bright frame
        bright_frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
        assert not processor.is_black_frame(bright_frame)
        
        # Create dim frame (should be detected as black)
        dim_frame = np.ones((480, 640, 3), dtype=np.uint8) * 20
        assert processor.is_black_frame(dim_frame)
        
        # Test with skip_black_frames disabled
        processor.config.skip_black_frames = False
        assert not processor.is_black_frame(black_frame)
    
    @patch('subprocess.run')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_extract_metadata_success(self, mock_stat, mock_exists, mock_run, mock_ffprobe_metadata):
        """Test successful metadata extraction."""
        processor = VideoProcessor()
        
        # Setup mocks
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024 * 1024
        
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = json.dumps(mock_ffprobe_metadata)
        mock_run.return_value.stderr = ""
        
        metadata = processor.extract_metadata("video.mp4")
        
        assert isinstance(metadata, VideoMetadata)
        assert metadata.duration_ms == 300000
        assert metadata.width == 1920
        assert metadata.height == 1080
        assert metadata.fps == pytest.approx(29.97, rel=1e-3)
        assert metadata.codec == "h264"
        assert metadata.file_size_bytes == 104857600
        assert metadata.bitrate == 2796202
        assert metadata.format_name == "matroska,webm"
    
    @patch('subprocess.run')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_extract_metadata_timeout(self, mock_stat, mock_exists, mock_run):
        """Test metadata extraction timeout."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024 * 1024
        mock_run.side_effect = subprocess.TimeoutExpired("ffprobe", 30)
        
        with pytest.raises(ProcessingTimeoutError):
            processor.extract_metadata("video.mp4")
    
    @patch('subprocess.run')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_extract_metadata_ffprobe_error(self, mock_stat, mock_exists, mock_run):
        """Test metadata extraction with FFprobe error."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024 * 1024
        mock_run.side_effect = subprocess.CalledProcessError(1, "ffprobe", stderr="Error message")
        
        with pytest.raises(VideoProcessingError):
            processor.extract_metadata("video.mp4")
    
    @patch('subprocess.run')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_extract_metadata_no_video_stream(self, mock_stat, mock_exists, mock_run):
        """Test metadata extraction with no video stream."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024 * 1024
        
        # Metadata with no video stream
        metadata = {"streams": [{"codec_type": "audio"}], "format": {}}
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = json.dumps(metadata)
        
        with pytest.raises(VideoProcessingError, match="No video stream found"):
            processor.extract_metadata("video.mp4")
    
    @patch('subprocess.run')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_extract_metadata_short_video(self, mock_stat, mock_exists, mock_run):
        """Test metadata extraction with video too short."""
        # Create processor with explicit configuration to ensure min_duration_seconds = 60
        processor = VideoProcessor()
        processor.config.min_duration_seconds = 60  # Override fixture config
        
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024 * 1024
        
        # Short video metadata (30 seconds, should be shorter than min_duration_seconds)
        metadata = {
            "streams": [{"codec_type": "video", "duration": "30.0", "width": 640, "height": 480,
                        "r_frame_rate": "30/1", "codec_name": "h264"}],
            "format": {"duration": "30.0", "size": "1048576"}
        }
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = json.dumps(metadata)
        mock_run.return_value.stderr = ""
        
        # Ensure the configuration has the expected minimum duration
        assert processor.config.min_duration_seconds == 60
        
        with pytest.raises(VideoProcessingError, match="Video too short"):
            processor.extract_metadata("video.mp4")
        
        # Verify mock was called
        mock_run.assert_called_once()
    
    @patch('cv2.VideoCapture')
    @patch('cv2.imwrite')
    @patch('pathlib.Path.mkdir')
    def test_extract_frames_success(self, mock_mkdir, mock_imwrite, mock_cap_class, 
                                   mock_video_metadata, temp_dir):
        """Test successful frame extraction."""
        processor = VideoProcessor()
        
        # Mock VideoCapture
        mock_cap = Mock()
        mock_cap_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        
        # Create sample frame
        sample_frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
        mock_cap.read.return_value = (True, sample_frame)
        
        # Mock metadata extraction and file validation
        with patch.object(processor, 'validate_video_file'), \
             patch.object(processor, 'extract_metadata', return_value=mock_video_metadata):
            frames = processor.extract_frames("video.mp4", temp_dir)
        
        assert len(frames) > 0
        assert all(isinstance(frame, FrameInfo) for frame in frames)
        
        # Verify VideoCapture calls
        mock_cap.isOpened.assert_called()
        mock_cap.read.assert_called()
        mock_cap.release.assert_called()
        
        # Verify frame saving
        assert mock_imwrite.called
    
    @patch('cv2.VideoCapture')
    def test_extract_frames_video_open_failed(self, mock_cap_class, temp_dir):
        """Test frame extraction with video open failure."""
        processor = VideoProcessor()
        
        mock_cap = Mock()
        mock_cap_class.return_value = mock_cap
        mock_cap.isOpened.return_value = False
        
        with patch.object(processor, 'validate_video_file'), \
             patch.object(processor, 'extract_metadata'):
            
            with pytest.raises(VideoExtractionError, match="Failed to open video file"):
                processor.extract_frames("video.mp4", temp_dir)
    
    @patch('cv2.VideoCapture')
    @patch('time.time')
    def test_extract_frames_timeout(self, mock_time, mock_cap_class, temp_dir):
        """Test frame extraction timeout."""
        processor = VideoProcessor()
        
        # Mock time to simulate timeout - use itertools.cycle for infinite sequence
        from itertools import cycle
        mock_time.side_effect = cycle([0, 10000])  # Large time difference repeats
        
        mock_cap = Mock()
        mock_cap_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        
        with patch.object(processor, 'validate_video_file'), \
             patch.object(processor, 'extract_metadata') as mock_extract:
            
            # Mock short video to avoid infinite loop
            mock_metadata = Mock()
            mock_metadata.duration_ms = 5000
            mock_extract.return_value = mock_metadata
            
            with pytest.raises(ProcessingTimeoutError):
                processor.extract_frames("video.mp4", temp_dir)
    
    @patch('cv2.VideoCapture')
    @patch('cv2.imwrite')
    def test_extract_single_frame_success(self, mock_imwrite, mock_cap_class, temp_dir):
        """Test successful single frame extraction."""
        processor = VideoProcessor()
        
        mock_cap = Mock()
        mock_cap_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        
        sample_frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
        mock_cap.read.return_value = (True, sample_frame)
        
        output_path = f"{temp_dir}/frame.jpg"
        
        with patch.object(processor, 'validate_video_file'):
            frame_info = processor.extract_single_frame("video.mp4", 5000, output_path)
        
        assert isinstance(frame_info, FrameInfo)
        assert frame_info.timestamp_ms == 5000
        assert frame_info.frame_path == output_path
        
        # Verify calls
        mock_cap.set.assert_called_with(cv2.CAP_PROP_POS_MSEC, 5000)
        mock_imwrite.assert_called()
    
    @patch('cv2.VideoCapture')
    def test_extract_single_frame_read_failed(self, mock_cap_class, temp_dir):
        """Test single frame extraction with read failure."""
        processor = VideoProcessor()
        
        mock_cap = Mock()
        mock_cap_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (False, None)
        
        with patch.object(processor, 'validate_video_file'):
            with pytest.raises(VideoExtractionError, match="Failed to read frame"):
                processor.extract_single_frame("video.mp4", 5000, f"{temp_dir}/frame.jpg")
    
    @patch('shutil.rmtree')
    @patch('pathlib.Path.exists')
    def test_cleanup_temp_files(self, mock_exists, mock_rmtree):
        """Test temporary file cleanup."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        
        processor.cleanup_temp_files("/tmp/test")
        
        mock_rmtree.assert_called_once_with("/tmp/test")
    
    @patch('shutil.rmtree')
    @patch('pathlib.Path.exists')
    def test_cleanup_temp_files_not_exists(self, mock_exists, mock_rmtree):
        """Test cleanup when directory doesn't exist."""
        processor = VideoProcessor()
        
        mock_exists.return_value = False
        
        processor.cleanup_temp_files("/tmp/nonexistent")
        
        mock_rmtree.assert_not_called()
    
    @patch('shutil.rmtree')
    @patch('pathlib.Path.exists')
    def test_cleanup_temp_files_error(self, mock_exists, mock_rmtree):
        """Test cleanup with error (should not raise)."""
        processor = VideoProcessor()
        
        mock_exists.return_value = True
        mock_rmtree.side_effect = OSError("Permission denied")
        
        # Should not raise exception
        processor.cleanup_temp_files("/tmp/test")
    
    def test_progress_callback(self, mock_cv2_videocapture, temp_dir):
        """Test progress callback functionality."""
        processor = VideoProcessor()
        
        progress_calls = []
        
        def progress_callback(current, total):
            progress_calls.append((current, total))
        
        with patch.object(processor, 'validate_video_file'), \
             patch.object(processor, 'extract_metadata') as mock_extract, \
             patch('cv2.imwrite'):
            
            # Mock short video
            mock_metadata = Mock()
            mock_metadata.duration_ms = 10000  # 10 seconds
            mock_extract.return_value = mock_metadata
            
            processor.extract_frames("video.mp4", temp_dir, progress_callback=progress_callback)
        
        # Should have received progress updates
        assert len(progress_calls) > 0
        assert all(isinstance(call[0], int) and isinstance(call[1], int) for call in progress_calls)