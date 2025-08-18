"""Subtitle processing module for Media Vectorizer.

This module provides subtitle processing capabilities including extraction
from video files, parsing of SRT/VTT files, text cleaning, and speaker
identification. It supports multiple subtitle formats and encodings.
"""

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json
import chardet

from src.processors.config import processing_config
from src.processors.exceptions import (
    SubtitleProcessingError,
    SubtitleExtractionError,
    SubtitleParsingError,
    ProcessingTimeoutError,
)
from src.utils.logging import LoggerMixin


class DialogueEntry:
    """Container for dialogue/subtitle entry information."""
    
    def __init__(
        self,
        start_time_ms: int,
        end_time_ms: int,
        text: str,
        speaker: Optional[str] = None,
        confidence: Optional[float] = None,
        track_id: Optional[int] = None,
    ):
        """Initialize dialogue entry.
        
        Args:
            start_time_ms: Start time in milliseconds
            end_time_ms: End time in milliseconds
            text: Dialogue text content
            speaker: Speaker name (optional)
            confidence: Speaker identification confidence (optional)
            track_id: Subtitle track ID (optional)
        """
        self.start_time_ms = start_time_ms
        self.end_time_ms = end_time_ms
        self.text = text
        self.speaker = speaker
        self.confidence = confidence
        self.track_id = track_id
    
    @property
    def duration_ms(self) -> int:
        """Get dialogue duration in milliseconds."""
        return self.end_time_ms - self.start_time_ms
    
    @property
    def start_time_seconds(self) -> float:
        """Get start time in seconds."""
        return self.start_time_ms / 1000.0
    
    @property
    def end_time_seconds(self) -> float:
        """Get end time in seconds."""
        return self.end_time_ms / 1000.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert dialogue entry to dictionary."""
        return {
            "start_time_ms": self.start_time_ms,
            "end_time_ms": self.end_time_ms,
            "start_time_seconds": self.start_time_seconds,
            "end_time_seconds": self.end_time_seconds,
            "duration_ms": self.duration_ms,
            "text": self.text,
            "speaker": self.speaker,
            "confidence": self.confidence,
            "track_id": self.track_id,
        }


class SubtitleTrack:
    """Container for subtitle track information."""
    
    def __init__(
        self,
        track_id: int,
        language: Optional[str] = None,
        title: Optional[str] = None,
        codec: Optional[str] = None,
        is_default: bool = False,
    ):
        """Initialize subtitle track.
        
        Args:
            track_id: Track ID number
            language: Language code (e.g., 'en', 'es')
            title: Track title/description
            codec: Subtitle codec (e.g., 'subrip', 'webvtt')
            is_default: Whether this is the default track
        """
        self.track_id = track_id
        self.language = language
        self.title = title
        self.codec = codec
        self.is_default = is_default
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert track info to dictionary."""
        return {
            "track_id": self.track_id,
            "language": self.language,
            "title": self.title,
            "codec": self.codec,
            "is_default": self.is_default,
        }


class SubtitleProcessor(LoggerMixin):
    """Subtitle processor for extracting and processing dialogue from media files."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize subtitle processor.
        
        Args:
            config: Optional configuration overrides
        """
        self.config = processing_config.subtitle
        if config:
            # Apply configuration overrides
            for key, value in config.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
        
        # Compile speaker detection patterns
        self.speaker_patterns = [
            re.compile(pattern, re.MULTILINE | re.DOTALL)
            for pattern in self.config.speaker_patterns
        ]
        
        self.logger.info(f"SubtitleProcessor initialized with config: {self.config}")
    
    def detect_subtitle_tracks(self, video_path: str) -> List[SubtitleTrack]:
        """Detect available subtitle tracks in video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of SubtitleTrack objects
            
        Raises:
            SubtitleExtractionError: If track detection fails
        """
        self.logger.debug(f"Detecting subtitle tracks in {video_path}")
        
        try:
            cmd = [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                "-select_streams", "s",  # Select subtitle streams only
                video_path
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                check=True
            )
            
            metadata = json.loads(result.stdout)
            tracks = []
            
            for stream in metadata.get("streams", []):
                if stream.get("codec_type") == "subtitle":
                    track = SubtitleTrack(
                        track_id=stream.get("index", 0),
                        language=stream.get("tags", {}).get("language"),
                        title=stream.get("tags", {}).get("title"),
                        codec=stream.get("codec_name"),
                        is_default=stream.get("disposition", {}).get("default", 0) == 1
                    )
                    tracks.append(track)
            
            self.logger.info(f"Found {len(tracks)} subtitle tracks in {video_path}")
            return tracks
            
        except subprocess.TimeoutExpired:
            raise ProcessingTimeoutError(
                "Subtitle track detection timeout",
                file_path=video_path,
                timeout_seconds=30,
                operation="track_detection"
            )
        except subprocess.CalledProcessError as e:
            raise SubtitleExtractionError(
                f"Failed to detect subtitle tracks: {e.stderr}",
                file_path=video_path,
                error_code="TRACK_DETECTION_FAILED",
                original_error=e
            )
        except json.JSONDecodeError as e:
            raise SubtitleExtractionError(
                f"Failed to parse track metadata: {str(e)}",
                file_path=video_path,
                error_code="METADATA_PARSE_ERROR",
                original_error=e
            )
    
    def extract_embedded_subtitles(
        self, 
        video_path: str, 
        output_path: str,
        track_id: Optional[int] = None,
        format: str = "srt"
    ) -> str:
        """Extract embedded subtitles from video file.
        
        Args:
            video_path: Path to video file
            output_path: Path to save extracted subtitles
            track_id: Specific track ID to extract (default: first available)
            format: Output format ('srt' or 'vtt')
            
        Returns:
            Path to extracted subtitle file
            
        Raises:
            SubtitleExtractionError: If extraction fails
        """
        self.logger.info(f"Extracting embedded subtitles from {video_path}")
        
        # Detect available tracks if no specific track requested
        if track_id is None:
            tracks = self.detect_subtitle_tracks(video_path)
            if not tracks:
                raise SubtitleExtractionError(
                    "No subtitle tracks found in video file",
                    file_path=video_path,
                    error_code="NO_SUBTITLE_TRACKS"
                )
            
            # Use default track or first available
            track_id = next(
                (t.track_id for t in tracks if t.is_default),
                tracks[0].track_id
            )
        
        try:
            # Create output directory
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Extract subtitles using FFmpeg
            cmd = [
                "ffmpeg",
                "-i", video_path,
                "-map", f"0:s:{track_id}",
                "-c:s", format,
                "-y",  # Overwrite output file
                output_path
            ]
            
            self.logger.debug(f"Running FFmpeg command: {' '.join(cmd)}")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,  # 5 minutes timeout
                check=True
            )
            
            if not Path(output_path).exists():
                raise SubtitleExtractionError(
                    "Subtitle extraction completed but output file not found",
                    file_path=video_path,
                    subtitle_track=track_id,
                    error_code="OUTPUT_FILE_MISSING"
                )
            
            self.logger.info(f"Subtitles extracted successfully to {output_path}")
            return output_path
            
        except subprocess.TimeoutExpired:
            raise ProcessingTimeoutError(
                "Subtitle extraction timeout",
                file_path=video_path,
                timeout_seconds=300,
                operation="subtitle_extraction"
            )
        except subprocess.CalledProcessError as e:
            raise SubtitleExtractionError(
                f"FFmpeg subtitle extraction failed: {e.stderr}",
                file_path=video_path,
                subtitle_track=track_id,
                error_code="FFMPEG_EXTRACTION_FAILED",
                original_error=e
            )
    
    def detect_encoding(self, file_path: str) -> str:
        """Detect character encoding of subtitle file.
        
        Args:
            file_path: Path to subtitle file
            
        Returns:
            Detected encoding name
        """
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read()
            
            result = chardet.detect(raw_data)
            encoding = result.get('encoding', 'utf-8')
            confidence = result.get('confidence', 0.0)
            
            self.logger.debug(f"Detected encoding: {encoding} (confidence: {confidence:.2f})")
            
            # Fallback to common encodings if confidence is low
            if confidence < 0.7:
                for fallback_encoding in ['utf-8', 'latin-1', 'cp1252']:
                    try:
                        with open(file_path, 'r', encoding=fallback_encoding) as f:
                            f.read()
                        encoding = fallback_encoding
                        self.logger.debug(f"Using fallback encoding: {encoding}")
                        break
                    except UnicodeDecodeError:
                        continue
            
            return encoding
            
        except Exception as e:
            self.logger.warning(f"Encoding detection failed, using utf-8: {e}")
            return 'utf-8'
    
    def parse_srt_file(self, file_path: str) -> List[DialogueEntry]:
        """Parse SRT subtitle file.
        
        Args:
            file_path: Path to SRT file
            
        Returns:
            List of DialogueEntry objects
            
        Raises:
            SubtitleParsingError: If parsing fails
        """
        self.logger.debug(f"Parsing SRT file: {file_path}")
        
        encoding = self.detect_encoding(file_path)
        
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
            
            # Split into subtitle blocks
            blocks = re.split(r'\n\s*\n', content.strip())
            dialogue_entries = []
            
            for i, block in enumerate(blocks):
                if not block.strip():
                    continue
                
                lines = block.strip().split('\n')
                if len(lines) < 3:
                    continue
                
                try:
                    # Parse subtitle number (first line)
                    subtitle_num = int(lines[0].strip())
                    
                    # Parse timing (second line)
                    timing_line = lines[1].strip()
                    start_time, end_time = self._parse_srt_timing(timing_line)
                    
                    # Parse text (remaining lines)
                    text_lines = lines[2:]
                    text = '\n'.join(text_lines).strip()
                    
                    # Clean and process text
                    cleaned_text = self.clean_text(text)
                    if not self._is_valid_text(cleaned_text):
                        continue
                    
                    # Identify speaker
                    speaker, speaker_confidence = self.identify_speaker(cleaned_text)
                    
                    dialogue_entry = DialogueEntry(
                        start_time_ms=start_time,
                        end_time_ms=end_time,
                        text=cleaned_text,
                        speaker=speaker,
                        confidence=speaker_confidence,
                    )
                    
                    dialogue_entries.append(dialogue_entry)
                    
                except (ValueError, IndexError) as e:
                    self.logger.warning(f"Failed to parse SRT block {i+1}: {e}")
                    continue
            
            self.logger.info(f"Parsed {len(dialogue_entries)} dialogue entries from SRT file")
            return dialogue_entries
            
        except UnicodeDecodeError as e:
            raise SubtitleParsingError(
                f"Failed to decode subtitle file with encoding {encoding}",
                file_path=file_path,
                encoding=encoding,
                error_code="ENCODING_ERROR",
                original_error=e
            )
        except FileNotFoundError:
            # Re-raise FileNotFoundError as-is for proper exception handling in tests
            raise
        except UnicodeDecodeError as e:
            raise SubtitleParsingError(
                f"Failed to decode subtitle file with encoding {encoding}",
                file_path=file_path,
                encoding=encoding,
                error_code="ENCODING_ERROR",
                original_error=e
            )
        except Exception as e:
            raise SubtitleParsingError(
                f"Failed to parse SRT file: {str(e)}",
                file_path=file_path,
                error_code="SRT_PARSE_ERROR",
                original_error=e
            )
    
    def parse_vtt_file(self, file_path: str) -> List[DialogueEntry]:
        """Parse VTT (WebVTT) subtitle file.
        
        Args:
            file_path: Path to VTT file
            
        Returns:
            List of DialogueEntry objects
            
        Raises:
            SubtitleParsingError: If parsing fails
        """
        self.logger.debug(f"Parsing VTT file: {file_path}")
        
        encoding = self.detect_encoding(file_path)
        
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
            
            # Check for WebVTT header
            if not content.startswith('WEBVTT'):
                raise SubtitleParsingError(
                    "Invalid VTT file: missing WEBVTT header",
                    file_path=file_path,
                    error_code="INVALID_VTT_HEADER"
                )
            
            # Split into cue blocks
            blocks = re.split(r'\n\s*\n', content)
            dialogue_entries = []
            
            for i, block in enumerate(blocks[1:], 1):  # Skip header block
                if not block.strip():
                    continue
                
                lines = block.strip().split('\n')
                if len(lines) < 2:
                    continue
                
                try:
                    # Find timing line (may have cue identifier before it)
                    timing_line = None
                    text_start_idx = 1
                    
                    for j, line in enumerate(lines):
                        if '-->' in line:
                            timing_line = line
                            text_start_idx = j + 1
                            break
                    
                    if not timing_line:
                        continue
                    
                    # Parse timing
                    start_time, end_time = self._parse_vtt_timing(timing_line)
                    
                    # Parse text
                    text_lines = lines[text_start_idx:]
                    text = '\n'.join(text_lines).strip()
                    
                    # Clean and process text
                    cleaned_text = self.clean_text(text)
                    if not self._is_valid_text(cleaned_text):
                        continue
                    
                    # Identify speaker
                    speaker, speaker_confidence = self.identify_speaker(cleaned_text)
                    
                    dialogue_entry = DialogueEntry(
                        start_time_ms=start_time,
                        end_time_ms=end_time,
                        text=cleaned_text,
                        speaker=speaker,
                        confidence=speaker_confidence,
                    )
                    
                    dialogue_entries.append(dialogue_entry)
                    
                except (ValueError, IndexError) as e:
                    self.logger.warning(f"Failed to parse VTT block {i}: {e}")
                    continue
            
            self.logger.info(f"Parsed {len(dialogue_entries)} dialogue entries from VTT file")
            return dialogue_entries
            
        except UnicodeDecodeError as e:
            raise SubtitleParsingError(
                f"Failed to decode subtitle file with encoding {encoding}",
                file_path=file_path,
                encoding=encoding,
                error_code="ENCODING_ERROR",
                original_error=e
            )
        except Exception as e:
            if isinstance(e, SubtitleParsingError):
                raise
            
            raise SubtitleParsingError(
                f"Failed to parse VTT file: {str(e)}",
                file_path=file_path,
                error_code="VTT_PARSE_ERROR",
                original_error=e
            )
    
    def _parse_srt_timing(self, timing_line: str) -> Tuple[int, int]:
        """Parse SRT timing line (e.g., '00:01:30,500 --> 00:01:33,400').
        
        Args:
            timing_line: SRT timing line
            
        Returns:
            Tuple of (start_time_ms, end_time_ms)
        """
        parts = timing_line.split(' --> ')
        if len(parts) != 2:
            raise ValueError(f"Invalid SRT timing format: {timing_line}")
        
        start_time = self._parse_srt_timestamp(parts[0].strip())
        end_time = self._parse_srt_timestamp(parts[1].strip())
        
        return start_time, end_time
    
    def _parse_vtt_timing(self, timing_line: str) -> Tuple[int, int]:
        """Parse VTT timing line (e.g., '00:01:30.500 --> 00:01:33.400').
        
        Args:
            timing_line: VTT timing line
            
        Returns:
            Tuple of (start_time_ms, end_time_ms)
        """
        # Remove any cue settings (after space)
        timing_part = timing_line.split(' ')[0:3]  # timestamp --> timestamp
        if len(timing_part) < 3 or timing_part[1] != '-->':
            raise ValueError(f"Invalid VTT timing format: {timing_line}")
        
        start_time = self._parse_vtt_timestamp(timing_part[0])
        end_time = self._parse_vtt_timestamp(timing_part[2])
        
        return start_time, end_time
    
    def _parse_srt_timestamp(self, timestamp: str) -> int:
        """Parse SRT timestamp (e.g., '00:01:30,500') to milliseconds.
        
        Args:
            timestamp: SRT timestamp string
            
        Returns:
            Timestamp in milliseconds
        """
        # Format: HH:MM:SS,mmm
        time_part, ms_part = timestamp.split(',')
        hours, minutes, seconds = map(int, time_part.split(':'))
        milliseconds = int(ms_part)
        
        total_ms = (hours * 3600 + minutes * 60 + seconds) * 1000 + milliseconds
        return total_ms
    
    def _parse_vtt_timestamp(self, timestamp: str) -> int:
        """Parse VTT timestamp (e.g., '00:01:30.500') to milliseconds.
        
        Args:
            timestamp: VTT timestamp string
            
        Returns:
            Timestamp in milliseconds
        """
        # Format: HH:MM:SS.mmm or MM:SS.mmm or SS.mmm
        if timestamp.count(':') == 2:
            # HH:MM:SS.mmm
            time_part, ms_part = timestamp.split('.')
            hours, minutes, seconds = map(int, time_part.split(':'))
        elif timestamp.count(':') == 1:
            # MM:SS.mmm
            time_part, ms_part = timestamp.split('.')
            minutes, seconds = map(int, time_part.split(':'))
            hours = 0
        else:
            # SS.mmm (seconds only)
            time_part, ms_part = timestamp.split('.')
            seconds = int(time_part)
            minutes = 0
            hours = 0
        
        milliseconds = int(ms_part)
        total_ms = (hours * 3600 + minutes * 60 + seconds) * 1000 + milliseconds
        return total_ms
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize subtitle text.
        
        Args:
            text: Raw subtitle text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        cleaned = text
        
        # Remove formatting tags if configured
        if self.config.remove_formatting_tags:
            # Remove HTML/XML tags
            cleaned = re.sub(r'<[^>]+>', '', cleaned)
            
            # Remove common subtitle formatting but preserve content in brackets
            cleaned = re.sub(r'\{[^}]+\}', '', cleaned)  # {formatting}
            # Only remove formatting brackets, not descriptive ones like [Bridge alarm sounds]
            # This regex preserves brackets with actual content
            if not re.match(r'^\[[^\]]+\]$', cleaned.strip()):
                cleaned = re.sub(r'\[[^\]]+\]', '', cleaned)  # [formatting]
        
        # Normalize whitespace if configured
        if self.config.normalize_whitespace:
            # Replace multiple whitespace with single space
            cleaned = re.sub(r'\s+', ' ', cleaned)
            
            # Remove leading/trailing whitespace
            cleaned = cleaned.strip()
        
        return cleaned
    
    def identify_speaker(self, text: str) -> Tuple[Optional[str], Optional[float]]:
        """Identify speaker from dialogue text.
        
        Args:
            text: Dialogue text
            
        Returns:
            Tuple of (speaker_name, confidence_score)
        """
        if not self.config.enable_speaker_detection:
            return None, None
        
        for pattern in self.speaker_patterns:
            match = pattern.match(text)
            if match:
                speaker = match.group(1).strip()
                # Simple confidence based on speaker name characteristics
                confidence = 0.8 if len(speaker) > 2 and speaker.isupper() else 0.6
                
                self.logger.debug(f"Identified speaker: {speaker} (confidence: {confidence})")
                return speaker, confidence
        
        return None, None
    
    def _is_valid_text(self, text: str) -> bool:
        """Check if text meets validation criteria.
        
        Args:
            text: Text to validate
            
        Returns:
            True if text is valid, False otherwise
        """
        if not text or not text.strip():
            return False
        
        text_length = len(text.strip())
        
        if text_length < self.config.min_text_length:
            return False
        
        if text_length > self.config.max_text_length:
            return False
        
        return True
    
    def process_subtitle_file(self, file_path: str) -> List[DialogueEntry]:
        """Process subtitle file based on its format.
        
        Args:
            file_path: Path to subtitle file
            
        Returns:
            List of DialogueEntry objects
            
        Raises:
            SubtitleProcessingError: If processing fails
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Subtitle file not found: {file_path}")
        
        file_ext = path.suffix.lower()
        
        if file_ext not in self.config.supported_extensions:
            raise SubtitleProcessingError(
                f"Unsupported subtitle format: {file_ext}",
                file_path=file_path,
                error_code="UNSUPPORTED_FORMAT"
            )
        
        self.logger.info(f"Processing subtitle file: {file_path}")
        
        try:
            if file_ext == '.srt':
                return self.parse_srt_file(file_path)
            elif file_ext == '.vtt':
                return self.parse_vtt_file(file_path)
            else:
                # For other formats, try to convert to SRT first
                return self._process_other_format(file_path)
                
        except Exception as e:
            if isinstance(e, (SubtitleParsingError, SubtitleProcessingError)):
                raise
            
            raise SubtitleProcessingError(
                f"Failed to process subtitle file: {str(e)}",
                file_path=file_path,
                error_code="PROCESSING_FAILED",
                original_error=e
            )
    
    def _process_other_format(self, file_path: str) -> List[DialogueEntry]:
        """Process non-SRT/VTT subtitle formats by converting to SRT.
        
        Args:
            file_path: Path to subtitle file
            
        Returns:
            List of DialogueEntry objects
        """
        with tempfile.NamedTemporaryFile(suffix='.srt', delete=False) as temp_file:
            temp_srt_path = temp_file.name
        
        try:
            # Convert to SRT using FFmpeg
            cmd = [
                "ffmpeg",
                "-i", file_path,
                "-c:s", "srt",
                "-y",
                temp_srt_path
            ]
            
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                check=True
            )
            
            # Parse converted SRT file
            return self.parse_srt_file(temp_srt_path)
            
        except subprocess.CalledProcessError as e:
            raise SubtitleProcessingError(
                f"Failed to convert subtitle format: {e.stderr}",
                file_path=file_path,
                error_code="FORMAT_CONVERSION_FAILED",
                original_error=e
            )
        finally:
            # Clean up temporary file
            try:
                Path(temp_srt_path).unlink()
            except Exception:
                pass