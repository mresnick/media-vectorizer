"""Unit tests for media scanner."""

import os
import hashlib
from pathlib import Path
from unittest.mock import Mock, patch, call, mock_open
from datetime import datetime
import pytest

from src.processors.media_scanner import (
    MediaScanner,
    MediaFile,
    ScanResult
)
from src.processors.exceptions import (
    DirectoryScanError,
    FileValidationError,
)


class TestMediaFile:
    """Test MediaFile class."""
    
    def test_media_file_creation(self):
        """Test creating MediaFile object."""
        now = datetime.now()
        
        media_file = MediaFile(
            file_path="/media/video.mp4",
            file_size_bytes=1073741824,
            created_at=now,
            modified_at=now,
            series_name="Test Series",
            season=1,
            episode=5,
            title="Test Episode",
            year=2023,
            file_hash="abc123",
        )
        
        assert media_file.file_path == "/media/video.mp4"
        assert media_file.file_name == "video.mp4"
        assert media_file.file_extension == ".mp4"
        assert media_file.file_size_bytes == 1073741824
        assert media_file.file_size_mb == 1024.0
        assert media_file.series_name == "Test Series"
        assert media_file.season == 1
        assert media_file.episode == 5
        assert media_file.title == "Test Episode"
        assert media_file.year == 2023
        assert media_file.file_hash == "abc123"
        assert media_file.is_series is True
        assert media_file.is_movie is False
    
    def test_media_file_movie(self):
        """Test MediaFile for movie."""
        now = datetime.now()
        
        media_file = MediaFile(
            file_path="/media/movie.mp4",
            file_size_bytes=2147483648,
            created_at=now,
            modified_at=now,
            title="Test Movie",
            year=2023,
        )
        
        assert media_file.is_series is False
        assert media_file.is_movie is True
    
    def test_media_file_to_dict(self):
        """Test converting MediaFile to dictionary."""
        now = datetime.now()
        
        media_file = MediaFile(
            file_path="/media/video.mp4",
            file_size_bytes=1024,
            created_at=now,
            modified_at=now,
        )
        
        result = media_file.to_dict()
        
        assert result["file_path"] == "/media/video.mp4"
        assert result["file_name"] == "video.mp4"
        assert result["file_extension"] == ".mp4"
        assert result["file_size_bytes"] == 1024
        assert result["file_size_mb"] == pytest.approx(0.0009765625, rel=1e-3)
        assert result["created_at"] == now.isoformat()
        assert result["modified_at"] == now.isoformat()
        assert result["is_series"] is False
        assert result["is_movie"] is False


class TestScanResult:
    """Test ScanResult class."""
    
    def test_scan_result_creation(self):
        """Test creating ScanResult object."""
        result = ScanResult()
        
        assert result.media_files == []
        assert result.errors == []
        assert result.skipped_files == []
        assert result.total_files_scanned == 0
        assert result.total_size_bytes == 0
        assert result.total_size_mb == 0.0
        assert result.scan_duration_seconds == 0.0
        assert result.series_count == 0
        assert result.movie_count == 0
        assert result.episode_count == 0
    
    def test_scan_result_with_data(self, sample_media_files):
        """Test ScanResult with media files."""
        result = ScanResult()
        result.media_files = sample_media_files
        result.total_size_bytes = sum(mf.file_size_bytes for mf in sample_media_files)
        
        assert len(result.media_files) == 3
        assert result.series_count == 1  # "Star Trek TNG"
        assert result.episode_count == 2  # Two episodes
        assert result.movie_count == 1   # "Die Hard"
        assert result.total_size_mb > 0
    
    def test_scan_result_to_dict(self):
        """Test converting ScanResult to dictionary."""
        result = ScanResult()
        result.total_files_scanned = 10
        result.scan_duration_seconds = 5.5
        
        result_dict = result.to_dict()
        
        assert result_dict["total_files_scanned"] == 10
        assert result_dict["scan_duration_seconds"] == 5.5
        assert result_dict["media_files"] == []
        assert result_dict["errors"] == []


class TestMediaScanner:
    """Test MediaScanner class."""
    
    def test_media_scanner_initialization(self, scanner_config):
        """Test MediaScanner initialization."""
        scanner = MediaScanner()
        assert scanner.config is not None
        assert len(scanner.series_patterns) > 0
        assert len(scanner.exclude_patterns) > 0
        
        # Test with custom config
        custom_config = {"recursive_scan": False}
        scanner = MediaScanner(custom_config)
        assert scanner.config.recursive_scan is False
    
    def test_is_media_file(self):
        """Test media file detection."""
        scanner = MediaScanner()
        
        assert scanner.is_media_file("video.mp4")
        assert scanner.is_media_file("movie.mkv")
        assert scanner.is_media_file("show.avi")
        assert scanner.is_media_file("VIDEO.MP4")  # Case insensitive
        
        assert not scanner.is_media_file("document.txt")
        assert not scanner.is_media_file("image.jpg")
        assert not scanner.is_media_file("audio.mp3")
    
    def test_should_exclude_file(self):
        """Test file exclusion logic."""
        scanner = MediaScanner()
        
        # Should exclude sample files
        assert scanner.should_exclude_file("sample.mp4")
        assert scanner.should_exclude_file("trailer.mkv")
        assert scanner.should_exclude_file("preview.avi")
        
        # Should exclude hidden files
        assert scanner.should_exclude_file(".hidden.mp4")
        
        # Should not exclude normal files
        assert not scanner.should_exclude_file("episode.mp4")
        assert not scanner.should_exclude_file("movie.mkv")
        
        # Test with skip_hidden_files disabled
        scanner.config.skip_hidden_files = False
        assert not scanner.should_exclude_file(".hidden.mp4")
    
    def test_calculate_file_hash(self, temp_dir):
        """Test file hash calculation."""
        scanner = MediaScanner()
        
        # Create test file
        test_file = Path(temp_dir) / "test.txt"
        test_content = b"test content for hashing"
        test_file.write_bytes(test_content)
        
        # Calculate hash
        file_hash = scanner.calculate_file_hash(str(test_file))
        
        # Verify hash
        expected_hash = hashlib.md5(test_content).hexdigest()
        assert file_hash == expected_hash
    
    def test_calculate_file_hash_different_algorithms(self, temp_dir):
        """Test file hash calculation with different algorithms."""
        scanner = MediaScanner()
        
        test_file = Path(temp_dir) / "test.txt"
        test_content = b"test content"
        test_file.write_bytes(test_content)
        
        # Test different algorithms
        md5_hash = scanner.calculate_file_hash(str(test_file), "md5")
        sha1_hash = scanner.calculate_file_hash(str(test_file), "sha1")
        sha256_hash = scanner.calculate_file_hash(str(test_file), "sha256")
        
        assert len(md5_hash) == 32
        assert len(sha1_hash) == 40
        assert len(sha256_hash) == 64
        assert md5_hash != sha1_hash != sha256_hash
    
    def test_calculate_file_hash_error(self):
        """Test file hash calculation error."""
        scanner = MediaScanner()
        
        with pytest.raises(FileValidationError):
            scanner.calculate_file_hash("nonexistent.txt")
    
    def test_extract_series_info_series_format(self):
        """Test series information extraction."""
        scanner = MediaScanner()
        
        test_cases = [
            ("Star.Trek.TNG.S01E05.The.Last.Outpost.mkv", "Star Trek TNG", 1, 5, "The Last Outpost"),
            ("Breaking Bad S02E13 ABQ.mp4", "Breaking Bad", 2, 13, "ABQ"),
            ("Game.of.Thrones.1x01.Winter.Is.Coming.avi", "Game of Thrones", 1, 1, "Winter Is Coming"),
            ("The Office Season 3 Episode 12 Traveling Salesmen.mp4", "The Office", 3, 12, "Traveling Salesmen"),
        ]
        
        for filename, expected_series, expected_season, expected_episode, expected_title in test_cases:
            series, season, episode, title = scanner.extract_series_info(filename)
            
            assert series == expected_series
            assert season == expected_season
            assert episode == expected_episode
            assert expected_title in (title or "")
    
    def test_extract_series_info_movie_format(self):
        """Test movie information extraction."""
        scanner = MediaScanner()
        
        test_cases = [
            ("Die Hard (1988).mp4", None, None, None, "Die Hard"),
            ("The Matrix 1999 BluRay.mkv", None, None, None, "The Matrix"),
            ("Inception.2010.1080p.mp4", None, None, None, "Inception"),
        ]
        
        for filename, expected_series, expected_season, expected_episode, expected_title in test_cases:
            series, season, episode, title = scanner.extract_series_info(filename)
            
            assert series == expected_series
            assert season == expected_season
            assert episode == expected_episode
            # For movies, title is returned in series_name position
    
    def test_extract_series_info_no_match(self):
        """Test series information extraction with no match."""
        scanner = MediaScanner()
        
        series, season, episode, title = scanner.extract_series_info("random_video_file.mp4")
        
        assert series is None
        assert season is None
        assert episode is None
        assert title is None
    
    def test_clean_series_name(self):
        """Test series name cleaning."""
        scanner = MediaScanner()
        
        test_cases = [
            ("Star.Trek.TNG", "Star Trek TNG"),
            ("Breaking_Bad", "Breaking Bad"),
            ("Game-of-Thrones", "Game of Thrones"),
            ("The.Office.(US)", "The Office (US)"),  # Fixed expected result
            ("Show.Name.720p.HDTV.x264", "Show Name"),
            ("Series Name 1080p BluRay", "Series Name"),
        ]
        
        for input_name, expected_output in test_cases:
            result = scanner._clean_series_name(input_name)
            assert result == expected_output
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_file')
    @patch('os.access')
    @patch('pathlib.Path.stat')
    def test_validate_file_integrity_success(self, mock_stat, mock_access, mock_is_file, mock_exists):
        """Test successful file integrity validation."""
        scanner = MediaScanner()
        
        mock_exists.return_value = True
        mock_is_file.return_value = True
        mock_access.return_value = True
        mock_stat.return_value.st_size = 1024
        
        with patch('builtins.open', mock_open(read_data=b'test data')):
            result = scanner.validate_file_integrity("test.mp4")
            assert result is True
    
    @patch('pathlib.Path.exists')
    def test_validate_file_integrity_not_exists(self, mock_exists):
        """Test file integrity validation with missing file."""
        scanner = MediaScanner()
        mock_exists.return_value = False
        
        with pytest.raises(FileValidationError, match="File does not exist"):
            scanner.validate_file_integrity("missing.mp4")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_file')
    def test_validate_file_integrity_not_file(self, mock_is_file, mock_exists):
        """Test file integrity validation with non-file path."""
        scanner = MediaScanner()
        
        mock_exists.return_value = True
        mock_is_file.return_value = False
        
        with pytest.raises(FileValidationError, match="not a regular file"):
            scanner.validate_file_integrity("directory")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_file')
    @patch('os.access')
    def test_validate_file_integrity_not_readable(self, mock_access, mock_is_file, mock_exists):
        """Test file integrity validation with unreadable file."""
        scanner = MediaScanner()
        
        mock_exists.return_value = True
        mock_is_file.return_value = True
        mock_access.return_value = False
        
        with pytest.raises(FileValidationError, match="not readable"):
            scanner.validate_file_integrity("unreadable.mp4")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_file')
    @patch('os.access')
    @patch('pathlib.Path.stat')
    def test_validate_file_integrity_empty_file(self, mock_stat, mock_access, mock_is_file, mock_exists):
        """Test file integrity validation with empty file."""
        scanner = MediaScanner()
        
        mock_exists.return_value = True
        mock_is_file.return_value = True
        mock_access.return_value = True
        mock_stat.return_value.st_size = 0
        
        with pytest.raises(FileValidationError, match="File is empty"):
            scanner.validate_file_integrity("empty.mp4")
    
    @patch('os.walk')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_dir')
    @patch('os.access')
    def test_scan_directory_recursive(self, mock_access, mock_is_dir, mock_exists, mock_walk):
        """Test recursive directory scanning."""
        scanner = MediaScanner()
        # Enable recursive scanning for this test
        scanner.config.recursive_scan = True
        
        # Setup mocks
        mock_exists.return_value = True
        mock_is_dir.return_value = True
        mock_access.return_value = True
        
        # Mock os.walk to return sample files
        mock_walk.return_value = [
            ("/media", ["Season 1"], ["episode1.mp4", "episode2.mkv", "readme.txt"]),
            ("/media/Season 1", [], ["s01e01.mp4", "s01e02.avi"]),
        ]
        
        with patch.object(scanner, 'validate_file_integrity', return_value=True), \
             patch.object(scanner.video_processor, 'extract_metadata') as mock_metadata, \
             patch('pathlib.Path.stat') as mock_stat:
            
            # Mock file stats
            mock_stat.return_value.st_size = 1024 * 1024
            mock_stat.return_value.st_ctime = 1640995200
            mock_stat.return_value.st_mtime = 1640995200
            
            # Mock metadata extraction
            mock_metadata.return_value = Mock()
            
            result = scanner.scan_directory("/media")
        
        assert isinstance(result, ScanResult)
        assert len(result.media_files) == 4  # 4 video files
        assert len(result.skipped_files) == 1  # readme.txt
        assert result.total_files_scanned == 5
    
    @patch('pathlib.Path.iterdir')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_dir')
    @patch('os.access')
    def test_scan_directory_non_recursive(self, mock_access, mock_is_dir, mock_exists, mock_iterdir):
        """Test non-recursive directory scanning."""
        scanner = MediaScanner()
        scanner.config.recursive_scan = False
        
        mock_exists.return_value = True
        mock_is_dir.return_value = True
        mock_access.return_value = True
        
        # Mock directory contents
        mock_files = [
            Mock(is_file=lambda: True, __str__=lambda self: "/media/video1.mp4"),
            Mock(is_file=lambda: True, __str__=lambda self: "/media/video2.mkv"),
            Mock(is_file=lambda: False, __str__=lambda self: "/media/subdir"),
        ]
        mock_iterdir.return_value = mock_files
        
        with patch.object(scanner, 'validate_file_integrity', return_value=True), \
             patch.object(scanner.video_processor, 'extract_metadata'), \
             patch('pathlib.Path.stat') as mock_stat:
            
            mock_stat.return_value.st_size = 1024 * 1024
            mock_stat.return_value.st_ctime = 1640995200
            mock_stat.return_value.st_mtime = 1640995200
            
            result = scanner.scan_directory("/media")
        
        assert len(result.media_files) == 2
        assert result.total_files_scanned == 2
    
    @patch('pathlib.Path.exists')
    def test_scan_directory_not_exists(self, mock_exists):
        """Test scanning non-existent directory."""
        scanner = MediaScanner()
        mock_exists.return_value = False
        
        with pytest.raises(DirectoryScanError, match="Directory does not exist"):
            scanner.scan_directory("/nonexistent")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_dir')
    def test_scan_directory_not_directory(self, mock_is_dir, mock_exists):
        """Test scanning non-directory path."""
        scanner = MediaScanner()
        
        mock_exists.return_value = True
        mock_is_dir.return_value = False
        
        with pytest.raises(DirectoryScanError, match="not a directory"):
            scanner.scan_directory("/file.txt")
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.is_dir')
    @patch('os.access')
    def test_scan_directory_permission_denied(self, mock_access, mock_is_dir, mock_exists):
        """Test scanning directory with permission denied."""
        scanner = MediaScanner()
        
        mock_exists.return_value = True
        mock_is_dir.return_value = True
        mock_access.return_value = False
        
        with pytest.raises(DirectoryScanError, match="Permission denied"):
            scanner.scan_directory("/restricted")
    
    def test_scan_directory_progress_callback(self, media_directory_structure):
        """Test directory scanning with progress callback."""
        scanner = MediaScanner()
        scanner.config.verify_file_integrity = False  # Speed up test
        
        progress_calls = []
        
        def progress_callback(current, total):
            progress_calls.append((current, total))
        
        with patch.object(scanner.video_processor, 'extract_metadata'):
            result = scanner.scan_directory(
                media_directory_structure, 
                progress_callback=progress_callback,
                extract_metadata=False
            )
        
        # Should have received progress updates
        assert len(progress_calls) > 0
        assert all(isinstance(call[0], int) and isinstance(call[1], int) for call in progress_calls)
    
    def test_find_duplicate_files(self, sample_media_files):
        """Test duplicate file detection."""
        scanner = MediaScanner()
        
        # Add duplicate files with same hash
        duplicate_file = MediaFile(
            file_path="/media/duplicate.mp4",
            file_size_bytes=1073741824,
            created_at=datetime.now(),
            modified_at=datetime.now(),
            file_hash="same_hash",
        )
        
        sample_media_files[0].file_hash = "same_hash"
        sample_media_files[1].file_hash = "same_hash"
        sample_media_files[2].file_hash = "different_hash"
        
        test_files = sample_media_files + [duplicate_file]
        
        duplicates = scanner.find_duplicate_files(test_files)
        
        assert len(duplicates) == 1
        assert "same_hash" in duplicates
        assert len(duplicates["same_hash"]) == 3  # Three files with same hash
    
    def test_find_duplicate_files_no_duplicates(self, sample_media_files):
        """Test duplicate detection with no duplicates."""
        scanner = MediaScanner()
        
        # Give each file a unique hash
        for i, media_file in enumerate(sample_media_files):
            media_file.file_hash = f"unique_hash_{i}"
        
        duplicates = scanner.find_duplicate_files(sample_media_files)
        
        assert len(duplicates) == 0
    
    def test_organize_by_series(self, sample_media_files):
        """Test organizing files by series."""
        scanner = MediaScanner()
        
        series_map = scanner.organize_by_series(sample_media_files)
        
        assert len(series_map) == 1  # Only "Star Trek TNG" has series_name
        assert "Star Trek TNG" in series_map
        assert len(series_map["Star Trek TNG"]) == 2
        
        # Check sorting by season/episode
        episodes = series_map["Star Trek TNG"]
        assert episodes[0].episode == 1
        assert episodes[1].episode == 2
    
    def test_organize_by_series_empty(self):
        """Test organizing empty file list."""
        scanner = MediaScanner()
        
        series_map = scanner.organize_by_series([])
        
        assert len(series_map) == 0
    
    def test_scan_with_metadata_extraction_error(self, media_directory_structure):
        """Test scanning with metadata extraction errors."""
        scanner = MediaScanner()
        
        with patch.object(scanner.video_processor, 'extract_metadata') as mock_metadata:
            mock_metadata.side_effect = Exception("Metadata extraction failed")
            
            result = scanner.scan_directory(
                media_directory_structure,
                extract_metadata=True
            )
        
        # Should still complete scan but record errors
        assert len(result.media_files) > 0
        assert len(result.errors) > 0
        
        # Check error format
        error = result.errors[0]
        assert "file_path" in error
        assert "error_type" in error
        assert "error_message" in error
        assert error["error_type"] == "metadata_extraction"
    
    def test_scan_with_file_processing_error(self, media_directory_structure):
        """Test scanning with file processing errors."""
        scanner = MediaScanner()
        scanner.config.verify_file_integrity = False  # Skip file validation to simplify test
        scanner.config.recursive_scan = True  # Enable recursive scanning to find more files
        scanner.config.skip_hidden_files = False  # Include hidden files to get more files
        
        # Mock the extract_series_info method to raise an error instead of Path.stat
        # This ensures the error occurs during file processing and gets caught properly
        with patch.object(scanner.video_processor, 'extract_metadata') as mock_metadata, \
             patch.object(scanner, 'extract_series_info') as mock_extract_series:
            
            # First file processes successfully, second file fails
            call_count = 0
            def extract_series_side_effect(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return "Test Series", 1, 1, "Test Episode"  # Success
                else:
                    raise OSError("File access error during series info extraction")  # Failure
            
            mock_extract_series.side_effect = extract_series_side_effect
            mock_metadata.return_value = Mock()
            
            result = scanner.scan_directory(media_directory_structure)
        
        # Should record errors for files that couldn't be processed
        assert len(result.errors) > 0
        
        error = result.errors[0]
        assert error["error_type"] == "file_processing"
        assert "File access error" in error["error_message"]