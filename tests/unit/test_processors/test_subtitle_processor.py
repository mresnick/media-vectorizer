"""Unit tests for subtitle processor."""

import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch, mock_open
import pytest

from src.processors.subtitle_processor import (
    SubtitleProcessor, 
    DialogueEntry, 
    SubtitleTrack
)
from src.processors.exceptions import (
    SubtitleProcessingError,
    SubtitleExtractionError,
    SubtitleParsingError,
    ProcessingTimeoutError,
)


class TestDialogueEntry:
    """Test DialogueEntry class."""
    
    def test_dialogue_entry_creation(self):
        """Test creating DialogueEntry object."""
        entry = DialogueEntry(
            start_time_ms=1000,
            end_time_ms=3000,
            text="PICARD: Make it so.",
            speaker="PICARD",
            confidence=0.8,
            track_id=1,
        )
        
        assert entry.start_time_ms == 1000
        assert entry.end_time_ms == 3000
        assert entry.duration_ms == 2000
        assert entry.start_time_seconds == 1.0
        assert entry.end_time_seconds == 3.0
        assert entry.text == "PICARD: Make it so."
        assert entry.speaker == "PICARD"
        assert entry.confidence == 0.8
        assert entry.track_id == 1
    
    def test_dialogue_entry_to_dict(self):
        """Test converting DialogueEntry to dictionary."""
        entry = DialogueEntry(
            start_time_ms=1000,
            end_time_ms=3000,
            text="Test dialogue",
        )
        
        result = entry.to_dict()
        
        assert result["start_time_ms"] == 1000
        assert result["end_time_ms"] == 3000
        assert result["start_time_seconds"] == 1.0
        assert result["end_time_seconds"] == 3.0
        assert result["duration_ms"] == 2000
        assert result["text"] == "Test dialogue"
        assert result["speaker"] is None
        assert result["confidence"] is None
        assert result["track_id"] is None


class TestSubtitleTrack:
    """Test SubtitleTrack class."""
    
    def test_subtitle_track_creation(self):
        """Test creating SubtitleTrack object."""
        track = SubtitleTrack(
            track_id=2,
            language="en",
            title="English",
            codec="subrip",
            is_default=True,
        )
        
        assert track.track_id == 2
        assert track.language == "en"
        assert track.title == "English"
        assert track.codec == "subrip"
        assert track.is_default is True
    
    def test_subtitle_track_to_dict(self):
        """Test converting SubtitleTrack to dictionary."""
        track = SubtitleTrack(track_id=1, language="es")
        
        result = track.to_dict()
        
        assert result["track_id"] == 1
        assert result["language"] == "es"
        assert result["title"] is None
        assert result["codec"] is None
        assert result["is_default"] is False


class TestSubtitleProcessor:
    """Test SubtitleProcessor class."""
    
    def test_subtitle_processor_initialization(self, subtitle_config):
        """Test SubtitleProcessor initialization."""
        processor = SubtitleProcessor()
        assert processor.config is not None
        assert len(processor.speaker_patterns) > 0
        
        # Test with custom config
        custom_config = {"min_text_length": 5}
        processor = SubtitleProcessor(custom_config)
        assert processor.config.min_text_length == 5
    
    @patch('subprocess.run')
    def test_detect_subtitle_tracks_success(self, mock_run):
        """Test successful subtitle track detection."""
        processor = SubtitleProcessor()
        
        # Mock FFprobe response
        metadata = {
            "streams": [
                {
                    "index": 2,
                    "codec_type": "subtitle",
                    "codec_name": "subrip",
                    "tags": {
                        "language": "eng",
                        "title": "English"
                    },
                    "disposition": {
                        "default": 1
                    }
                },
                {
                    "index": 3,
                    "codec_type": "subtitle",
                    "codec_name": "subrip",
                    "tags": {
                        "language": "spa",
                        "title": "Spanish"
                    },
                    "disposition": {
                        "default": 0
                    }
                }
            ]
        }
        
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = json.dumps(metadata)
        
        tracks = processor.detect_subtitle_tracks("video.mkv")
        
        assert len(tracks) == 2
        assert tracks[0].track_id == 2
        assert tracks[0].language == "eng"
        assert tracks[0].title == "English"
        assert tracks[0].codec == "subrip"
        assert tracks[0].is_default is True
        
        assert tracks[1].track_id == 3
        assert tracks[1].language == "spa"
        assert tracks[1].is_default is False
    
    @patch('subprocess.run')
    def test_detect_subtitle_tracks_timeout(self, mock_run):
        """Test subtitle track detection timeout."""
        processor = SubtitleProcessor()
        
        mock_run.side_effect = subprocess.TimeoutExpired("ffprobe", 30)
        
        with pytest.raises(ProcessingTimeoutError):
            processor.detect_subtitle_tracks("video.mkv")
    
    @patch('subprocess.run')
    def test_detect_subtitle_tracks_ffprobe_error(self, mock_run):
        """Test subtitle track detection with FFprobe error."""
        processor = SubtitleProcessor()
        
        mock_run.side_effect = subprocess.CalledProcessError(1, "ffprobe", stderr="Error")
        
        with pytest.raises(SubtitleExtractionError):
            processor.detect_subtitle_tracks("video.mkv")
    
    @patch('subprocess.run')
    def test_detect_subtitle_tracks_no_tracks(self, mock_run):
        """Test subtitle track detection with no tracks."""
        processor = SubtitleProcessor()
        
        metadata = {"streams": []}
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = json.dumps(metadata)
        
        tracks = processor.detect_subtitle_tracks("video.mkv")
        
        assert len(tracks) == 0
    
    @patch('subprocess.run')
    @patch('pathlib.Path.mkdir')
    @patch('pathlib.Path.exists')
    def test_extract_embedded_subtitles_success(self, mock_exists, mock_mkdir, mock_run):
        """Test successful embedded subtitle extraction."""
        processor = SubtitleProcessor()
        
        # Mock track detection
        with patch.object(processor, 'detect_subtitle_tracks') as mock_detect:
            mock_track = SubtitleTrack(track_id=2, is_default=True)
            mock_detect.return_value = [mock_track]
            
            mock_exists.return_value = True
            mock_run.return_value.returncode = 0
            
            result = processor.extract_embedded_subtitles("video.mkv", "output.srt")
            
            assert result == "output.srt"
            mock_run.assert_called_once()
            
            # Verify FFmpeg command
            args = mock_run.call_args[0][0]
            assert "ffmpeg" in args
            assert "-map" in args
            assert "0:s:2" in args
    
    @patch('subprocess.run')
    def test_extract_embedded_subtitles_no_tracks(self, mock_run):
        """Test embedded subtitle extraction with no tracks."""
        processor = SubtitleProcessor()
        
        with patch.object(processor, 'detect_subtitle_tracks', return_value=[]):
            with pytest.raises(SubtitleExtractionError, match="No subtitle tracks found"):
                processor.extract_embedded_subtitles("video.mkv", "output.srt")
    
    @patch('subprocess.run')
    @patch('pathlib.Path.exists')
    def test_extract_embedded_subtitles_output_missing(self, mock_exists, mock_run):
        """Test embedded subtitle extraction with missing output file."""
        processor = SubtitleProcessor()
        
        with patch.object(processor, 'detect_subtitle_tracks') as mock_detect:
            mock_track = SubtitleTrack(track_id=2)
            mock_detect.return_value = [mock_track]
            
            mock_exists.return_value = False  # Output file not created
            mock_run.return_value.returncode = 0
            
            with pytest.raises(SubtitleExtractionError, match="output file not found"):
                processor.extract_embedded_subtitles("video.mkv", "output.srt")
    
    def test_detect_encoding(self, temp_dir):
        """Test character encoding detection."""
        processor = SubtitleProcessor()
        
        # Create test file with UTF-8 encoding
        test_file = Path(temp_dir) / "test.srt"
        test_content = "Test content with unicode: café"
        test_file.write_text(test_content, encoding='utf-8')
        
        encoding = processor.detect_encoding(str(test_file))
        assert encoding in ['utf-8', 'UTF-8']
    
    def test_detect_encoding_fallback(self, temp_dir):
        """Test encoding detection with fallback."""
        processor = SubtitleProcessor()
        
        # Create test file with Latin-1 encoding
        test_file = Path(temp_dir) / "test.srt"
        test_content = "Test content"
        test_file.write_bytes(test_content.encode('latin-1'))
        
        with patch('chardet.detect', return_value={'encoding': 'unknown', 'confidence': 0.3}):
            encoding = processor.detect_encoding(str(test_file))
            assert encoding in ['utf-8', 'latin-1', 'cp1252']
    
    def test_parse_srt_file_success(self, sample_srt_file):
        """Test successful SRT file parsing."""
        processor = SubtitleProcessor()
        
        entries = processor.parse_srt_file(sample_srt_file)
        
        assert len(entries) == 4
        
        # Check first entry
        assert entries[0].start_time_ms == 1000
        assert entries[0].end_time_ms == 3000
        assert entries[0].text == "PICARD: Make it so."
        assert entries[0].speaker == "PICARD"
        
        # Check second entry
        assert entries[1].start_time_ms == 4500
        assert entries[1].end_time_ms == 7200
        assert entries[1].text == "DATA: Captain, I am detecting unusual readings."
        assert entries[1].speaker == "DATA"
        
        # Check entry without speaker
        assert entries[3].text == "[Bridge alarm sounds]"
        assert entries[3].speaker is None
    
    def test_parse_srt_file_not_found(self):
        """Test SRT file parsing with missing file."""
        processor = SubtitleProcessor()
        
        with pytest.raises(FileNotFoundError):
            processor.parse_srt_file("nonexistent.srt")
    
    def test_parse_vtt_file_success(self, sample_vtt_file):
        """Test successful VTT file parsing."""
        processor = SubtitleProcessor()
        
        entries = processor.parse_vtt_file(sample_vtt_file)
        
        assert len(entries) == 4
        
        # Check first entry
        assert entries[0].start_time_ms == 1000
        assert entries[0].end_time_ms == 3000
        assert entries[0].text == "PICARD: Make it so."
        assert entries[0].speaker == "PICARD"
    
    def test_parse_vtt_file_invalid_header(self, temp_dir):
        """Test VTT file parsing with invalid header."""
        processor = SubtitleProcessor()
        
        # Create VTT file without proper header
        vtt_file = Path(temp_dir) / "invalid.vtt"
        vtt_file.write_text("Invalid content")
        
        with pytest.raises(SubtitleParsingError, match="missing WEBVTT header"):
            processor.parse_vtt_file(str(vtt_file))
    
    def test_parse_srt_timestamp(self):
        """Test SRT timestamp parsing."""
        processor = SubtitleProcessor()
        
        assert processor._parse_srt_timestamp("00:01:30,500") == 90500
        assert processor._parse_srt_timestamp("00:00:05,000") == 5000
        assert processor._parse_srt_timestamp("01:23:45,678") == 5025678
    
    def test_parse_vtt_timestamp(self):
        """Test VTT timestamp parsing."""
        processor = SubtitleProcessor()
        
        assert processor._parse_vtt_timestamp("00:01:30.500") == 90500
        assert processor._parse_vtt_timestamp("01:30.500") == 90500  # MM:SS format
        assert processor._parse_vtt_timestamp("05.000") == 5000
    
    def test_parse_srt_timing(self):
        """Test SRT timing line parsing."""
        processor = SubtitleProcessor()
        
        start, end = processor._parse_srt_timing("00:01:30,500 --> 00:01:33,400")
        assert start == 90500
        assert end == 93400
        
        with pytest.raises(ValueError):
            processor._parse_srt_timing("invalid timing")
    
    def test_parse_vtt_timing(self):
        """Test VTT timing line parsing."""
        processor = SubtitleProcessor()
        
        start, end = processor._parse_vtt_timing("00:01:30.500 --> 00:01:33.400")
        assert start == 90500
        assert end == 93400
        
        # With cue settings
        start, end = processor._parse_vtt_timing("00:01:30.500 --> 00:01:33.400 align:center")
        assert start == 90500
        assert end == 93400
        
        with pytest.raises(ValueError):
            processor._parse_vtt_timing("invalid timing")
    
    def test_clean_text(self):
        """Test text cleaning functionality."""
        processor = SubtitleProcessor()
        
        # Test HTML tag removal
        text = "<i>Italic text</i> and <b>bold text</b>"
        cleaned = processor.clean_text(text)
        assert cleaned == "Italic text and bold text"
        
        # Test formatting removal
        text = "{formatting}Text with [brackets]"
        cleaned = processor.clean_text(text)
        assert cleaned == "Text with"
        
        # Test whitespace normalization
        text = "Text   with    multiple   spaces"
        cleaned = processor.clean_text(text)
        assert cleaned == "Text with multiple spaces"
        
        # Test with disabled formatting removal
        processor.config.remove_formatting_tags = False
        text = "<i>Keep tags</i>"
        cleaned = processor.clean_text(text)
        assert "<i>" in cleaned
    
    def test_identify_speaker(self):
        """Test speaker identification."""
        processor = SubtitleProcessor()
        
        # Test with speaker pattern
        speaker, confidence = processor.identify_speaker("PICARD: Make it so.")
        assert speaker == "PICARD"
        assert confidence == 0.8
        
        # Test with bracket pattern
        speaker, confidence = processor.identify_speaker("[Data] Fascinating.")
        assert speaker == "Data"
        assert confidence == 0.6  # Lower confidence for mixed case
        
        # Test without speaker
        speaker, confidence = processor.identify_speaker("Just dialogue text.")
        assert speaker is None
        assert confidence is None
        
        # Test with disabled speaker detection
        processor.config.enable_speaker_detection = False
        speaker, confidence = processor.identify_speaker("PICARD: Make it so.")
        assert speaker is None
        assert confidence is None
    
    def test_is_valid_text(self):
        """Test text validation."""
        processor = SubtitleProcessor()
        
        # Valid text
        assert processor._is_valid_text("Valid dialogue text")
        
        # Too short
        assert not processor._is_valid_text("Hi")
        
        # Empty text
        assert not processor._is_valid_text("")
        assert not processor._is_valid_text("   ")
        
        # Too long (create text longer than max_text_length)
        long_text = "x" * (processor.config.max_text_length + 1)
        assert not processor._is_valid_text(long_text)
    
    def test_process_subtitle_file_srt(self, sample_srt_file):
        """Test processing SRT subtitle file."""
        processor = SubtitleProcessor()
        
        entries = processor.process_subtitle_file(sample_srt_file)
        
        assert len(entries) == 4
        assert all(isinstance(entry, DialogueEntry) for entry in entries)
    
    def test_process_subtitle_file_vtt(self, sample_vtt_file):
        """Test processing VTT subtitle file."""
        processor = SubtitleProcessor()
        
        entries = processor.process_subtitle_file(sample_vtt_file)
        
        assert len(entries) == 4
        assert all(isinstance(entry, DialogueEntry) for entry in entries)
    
    def test_process_subtitle_file_not_found(self):
        """Test processing non-existent subtitle file."""
        processor = SubtitleProcessor()
        
        with pytest.raises(FileNotFoundError):
            processor.process_subtitle_file("nonexistent.srt")
    
    def test_process_subtitle_file_unsupported_format(self, temp_dir):
        """Test processing unsupported subtitle format."""
        processor = SubtitleProcessor()
        
        # Create file with unsupported extension
        unsupported_file = Path(temp_dir) / "subtitle.txt"
        unsupported_file.write_text("Some content")
        
        with pytest.raises(SubtitleProcessingError, match="Unsupported subtitle format"):
            processor.process_subtitle_file(str(unsupported_file))
    
    @patch('subprocess.run')
    @patch('tempfile.NamedTemporaryFile')
    def test_process_other_format(self, mock_temp, mock_run, temp_dir):
        """Test processing other subtitle formats via conversion."""
        processor = SubtitleProcessor()
        
        # Create ASS file
        ass_file = Path(temp_dir) / "subtitle.ass"
        ass_file.write_text("[Script Info]\nTitle: Test")
        
        # Mock temporary file
        temp_srt = Path(temp_dir) / "temp.srt"
        temp_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nTest dialogue\n")
        
        mock_temp.return_value.__enter__.return_value.name = str(temp_srt)
        mock_run.return_value.returncode = 0
        
        entries = processor._process_other_format(str(ass_file))
        
        assert len(entries) == 1
        assert entries[0].text == "Test dialogue"
        
        # Verify FFmpeg was called
        mock_run.assert_called_once()
        args = mock_run.call_args[0][0]
        assert "ffmpeg" in args
    
    @patch('subprocess.run')
    def test_process_other_format_conversion_failed(self, mock_run, temp_dir):
        """Test other format processing with conversion failure."""
        processor = SubtitleProcessor()
        
        ass_file = Path(temp_dir) / "subtitle.ass"
        ass_file.write_text("[Script Info]\nTitle: Test")
        
        mock_run.side_effect = subprocess.CalledProcessError(1, "ffmpeg", stderr="Error")
        
        with pytest.raises(SubtitleProcessingError, match="Failed to convert subtitle format"):
            processor._process_other_format(str(ass_file))
    
    def test_malformed_srt_handling(self, temp_dir):
        """Test handling of malformed SRT content."""
        processor = SubtitleProcessor()
        
        # Create malformed SRT file
        malformed_content = """1
Invalid timing line
Some dialogue text

2
00:00:05,000 --> 00:00:07,000
Valid dialogue
"""
        
        srt_file = Path(temp_dir) / "malformed.srt"
        srt_file.write_text(malformed_content)
        
        # Should skip malformed entries but process valid ones
        entries = processor.parse_srt_file(str(srt_file))
        
        assert len(entries) == 1
        assert entries[0].text == "Valid dialogue"
    
    def test_encoding_error_handling(self, temp_dir):
        """Test handling of encoding errors."""
        processor = SubtitleProcessor()
        
        # Create file with problematic encoding
        srt_file = Path(temp_dir) / "encoding_test.srt"
        srt_file.write_bytes(b'\xff\xfe\x00\x00Invalid UTF-8')
        
        with patch.object(processor, 'detect_encoding', return_value='utf-8'):
            with pytest.raises(SubtitleParsingError, match="Failed to decode"):
                processor.parse_srt_file(str(srt_file))