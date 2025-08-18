"""Media scanner module for Media Vectorizer.

This module provides media scanning capabilities including directory traversal,
file discovery, metadata extraction, and series/episode organization. It supports
recursive scanning and handles various media file formats.
"""

import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Any, Set
import mimetypes
from datetime import datetime

from src.processors.config import processing_config
from src.processors.video_processor import VideoProcessor, VideoMetadata
from src.processors.exceptions import (
    MediaScannerError,
    DirectoryScanError,
    FileValidationError,
    raise_permission_error,
)
from src.utils.logging import LoggerMixin


class MediaFile:
    """Container for media file information."""
    
    def __init__(
        self,
        file_path: str,
        file_size_bytes: int,
        created_at: datetime,
        modified_at: datetime,
        series_name: Optional[str] = None,
        season: Optional[int] = None,
        episode: Optional[int] = None,
        title: Optional[str] = None,
        year: Optional[int] = None,
        file_hash: Optional[str] = None,
        video_metadata: Optional[VideoMetadata] = None,
    ):
        """Initialize media file information.
        
        Args:
            file_path: Full path to the media file
            file_size_bytes: File size in bytes
            created_at: File creation timestamp
            modified_at: File modification timestamp
            series_name: Detected series name (optional)
            season: Season number (optional)
            episode: Episode number (optional)
            title: Episode/movie title (optional)
            year: Release year (optional)
            file_hash: File content hash (optional)
            video_metadata: Video metadata (optional)
        """
        self.file_path = file_path
        self.file_size_bytes = file_size_bytes
        self.created_at = created_at
        self.modified_at = modified_at
        self.series_name = series_name
        self.season = season
        self.episode = episode
        self.title = title
        self.year = year
        self.file_hash = file_hash
        self.video_metadata = video_metadata
    
    @property
    def file_name(self) -> str:
        """Get file name without path."""
        return Path(self.file_path).name
    
    @property
    def file_extension(self) -> str:
        """Get file extension."""
        return Path(self.file_path).suffix.lower()
    
    @property
    def file_size_mb(self) -> float:
        """Get file size in megabytes."""
        return self.file_size_bytes / (1024 * 1024)
    
    @property
    def is_series(self) -> bool:
        """Check if this is a series episode."""
        return self.season is not None and self.episode is not None
    
    @property
    def is_movie(self) -> bool:
        """Check if this is a movie."""
        return not self.is_series and self.year is not None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert media file to dictionary."""
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_extension": self.file_extension,
            "file_size_bytes": self.file_size_bytes,
            "file_size_mb": self.file_size_mb,
            "created_at": self.created_at.isoformat(),
            "modified_at": self.modified_at.isoformat(),
            "series_name": self.series_name,
            "season": self.season,
            "episode": self.episode,
            "title": self.title,
            "year": self.year,
            "file_hash": self.file_hash,
            "is_series": self.is_series,
            "is_movie": self.is_movie,
            "video_metadata": self.video_metadata.to_dict() if self.video_metadata else None,
        }


class ScanResult:
    """Container for media scan results."""
    
    def __init__(self):
        """Initialize scan result."""
        self.media_files: List[MediaFile] = []
        self.errors: List[Dict[str, Any]] = []
        self.skipped_files: List[str] = []
        self.total_files_scanned: int = 0
        self.total_size_bytes: int = 0
        self.scan_duration_seconds: float = 0.0
    
    @property
    def total_size_mb(self) -> float:
        """Get total size in megabytes."""
        return self.total_size_bytes / (1024 * 1024)
    
    @property
    def series_count(self) -> int:
        """Get number of unique series."""
        series_names = {mf.series_name for mf in self.media_files if mf.series_name}
        return len(series_names)
    
    @property
    def movie_count(self) -> int:
        """Get number of movies."""
        return len([mf for mf in self.media_files if mf.is_movie])
    
    @property
    def episode_count(self) -> int:
        """Get number of episodes."""
        return len([mf for mf in self.media_files if mf.is_series])
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert scan result to dictionary."""
        return {
            "media_files": [mf.to_dict() for mf in self.media_files],
            "errors": self.errors,
            "skipped_files": self.skipped_files,
            "total_files_scanned": self.total_files_scanned,
            "total_size_bytes": self.total_size_bytes,
            "total_size_mb": self.total_size_mb,
            "scan_duration_seconds": self.scan_duration_seconds,
            "series_count": self.series_count,
            "movie_count": self.movie_count,
            "episode_count": self.episode_count,
        }


class MediaScanner(LoggerMixin):
    """Media scanner for discovering and organizing media files."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize media scanner.
        
        Args:
            config: Optional configuration overrides
        """
        self.config = processing_config.scanner
        self.video_config = processing_config.video
        
        if config:
            # Apply configuration overrides
            for key, value in config.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
        
        # Compile regex patterns
        self.series_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.config.series_patterns
        ]
        
        self.exclude_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.config.exclude_patterns
        ]
        
        # Initialize video processor for metadata extraction
        self.video_processor = VideoProcessor()
        
        self.logger.info(f"MediaScanner initialized with config: {self.config}")
    
    def is_media_file(self, file_path: str) -> bool:
        """Check if file is a supported media file.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if file is supported media format
        """
        file_ext = Path(file_path).suffix.lower()
        return file_ext in self.video_config.supported_extensions
    
    def should_exclude_file(self, file_path: str) -> bool:
        """Check if file should be excluded from scanning.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if file should be excluded
        """
        file_name = Path(file_path).name
        
        # Check exclude patterns
        for pattern in self.exclude_patterns:
            if pattern.search(file_name):
                return True
        
        # Skip hidden files if configured
        if self.config.skip_hidden_files and file_name.startswith('.'):
            return True
        
        return False
    
    def calculate_file_hash(self, file_path: str, algorithm: str = "md5") -> str:
        """Calculate hash of file content.
        
        Args:
            file_path: Path to file
            algorithm: Hash algorithm ('md5', 'sha1', 'sha256')
            
        Returns:
            Hexadecimal hash string
            
        Raises:
            FileValidationError: If hash calculation fails
        """
        try:
            hash_obj = hashlib.new(algorithm)
            
            with open(file_path, 'rb') as f:
                # Read file in chunks to handle large files
                for chunk in iter(lambda: f.read(8192), b""):
                    hash_obj.update(chunk)
            
            return hash_obj.hexdigest()
            
        except Exception as e:
            raise FileValidationError(
                f"Failed to calculate {algorithm} hash",
                file_path=file_path,
                validation_type="hash_calculation",
                error_code="HASH_CALCULATION_FAILED",
                original_error=e
            )
    
    def extract_series_info(self, file_path: str) -> Tuple[Optional[str], Optional[int], Optional[int], Optional[str]]:
        """Extract series information from file path.
        
        Args:
            file_path: Path to media file
            
        Returns:
            Tuple of (series_name, season, episode, title)
        """
        path = Path(file_path)
        file_name = path.stem  # Filename without extension
        
        # Try each series pattern
        for pattern in self.series_patterns:
            match = pattern.search(file_name)
            if match:
                groups = match.groups()
                
                if len(groups) >= 3:
                    series_name = groups[0].strip()
                    season = int(groups[1]) if groups[1] else None
                    episode = int(groups[2]) if groups[2] else None
                    
                    # Clean up series name
                    series_name = self._clean_series_name(series_name)
                    
                    # Try to extract title from remaining text
                    title = self._extract_title(file_name, match)
                    
                    self.logger.debug(
                        f"Extracted series info: {series_name} S{season:02d}E{episode:02d} - {title}"
                    )
                    
                    return series_name, season, episode, title
        
        # If no series pattern matches, try to extract year for movies
        year_match = re.search(r'\b(19|20)\d{2}\b', file_name)
        if year_match:
            year = int(year_match.group())
            # Use directory name or filename as movie title
            title = self._clean_series_name(path.parent.name or file_name)
            
            self.logger.debug(f"Extracted movie info: {title} ({year})")
            return None, None, None, title  # Return title in series_name position for movies
        
        return None, None, None, None
    
    def _clean_series_name(self, name: str) -> str:
        """Clean and normalize series name.
        
        Args:
            name: Raw series name
            
        Returns:
            Cleaned series name
        """
        # Remove common separators and normalize
        cleaned = re.sub(r'[\._\-]+', ' ', name)
        
        # Remove year in parentheses
        cleaned = re.sub(r'\s*\(\d{4}\)\s*', ' ', cleaned)
        
        # Remove quality indicators
        cleaned = re.sub(r'\b(720p|1080p|4k|hdtv|bluray|webrip|dvdrip)\b', '', cleaned, flags=re.IGNORECASE)
        
        # Remove codec information
        cleaned = re.sub(r'\b(x264|x265|h264|h265|xvid|divx)\b', '', cleaned, flags=re.IGNORECASE)
        
        # Normalize whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned
    
    def _extract_title(self, file_name: str, series_match: re.Match) -> Optional[str]:
        """Extract episode title from filename after series info.
        
        Args:
            file_name: Original filename
            series_match: Regex match object for series info
            
        Returns:
            Episode title or None
        """
        # Get text after the series match
        remaining_text = file_name[series_match.end():].strip()
        
        if not remaining_text:
            return None
        
        # Remove common separators at the beginning
        remaining_text = re.sub(r'^[\._\-\s]+', '', remaining_text)
        
        # Remove quality/codec info
        title = re.sub(r'\b(720p|1080p|4k|hdtv|bluray|webrip|dvdrip|x264|x265|h264|h265|xvid|divx)\b.*$', 
                      '', remaining_text, flags=re.IGNORECASE)
        
        # Clean up title
        title = re.sub(r'[\._\-]+', ' ', title)
        title = re.sub(r'\s+', ' ', title).strip()
        
        return title if title else None
    
    def validate_file_integrity(self, file_path: str) -> bool:
        """Validate file integrity and accessibility.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if file is valid and accessible
            
        Raises:
            FileValidationError: If validation fails
        """
        path = Path(file_path)
        
        try:
            # Check if file exists and is readable
            if not path.exists():
                raise FileValidationError(
                    "File does not exist",
                    file_path=file_path,
                    validation_type="existence",
                    error_code="FILE_NOT_FOUND"
                )
            
            if not path.is_file():
                raise FileValidationError(
                    "Path is not a regular file",
                    file_path=file_path,
                    validation_type="file_type",
                    error_code="NOT_A_FILE"
                )
            
            # Check file permissions
            if not os.access(file_path, os.R_OK):
                raise FileValidationError(
                    "File is not readable",
                    file_path=file_path,
                    validation_type="permissions",
                    error_code="NOT_READABLE"
                )
            
            # Check file size
            file_size = path.stat().st_size
            if file_size == 0:
                raise FileValidationError(
                    "File is empty",
                    file_path=file_path,
                    validation_type="size",
                    actual_value="0 bytes",
                    error_code="EMPTY_FILE"
                )
            
            # Try to open file to verify it's not corrupted
            try:
                with open(file_path, 'rb') as f:
                    f.read(1024)  # Read first 1KB
            except Exception as e:
                raise FileValidationError(
                    f"File appears to be corrupted: {str(e)}",
                    file_path=file_path,
                    validation_type="corruption",
                    error_code="FILE_CORRUPTED",
                    original_error=e
                )
            
            return True
            
        except FileValidationError:
            raise
        except Exception as e:
            raise FileValidationError(
                f"File validation failed: {str(e)}",
                file_path=file_path,
                validation_type="general",
                error_code="VALIDATION_FAILED",
                original_error=e
            )
    
    def scan_directory(
        self,
        directory_path: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        extract_metadata: bool = True,
        calculate_hashes: bool = False,
    ) -> ScanResult:
        """Scan directory for media files.
        
        Args:
            directory_path: Path to directory to scan
            progress_callback: Optional callback for progress updates (current, total)
            extract_metadata: Whether to extract video metadata
            calculate_hashes: Whether to calculate file hashes
            
        Returns:
            ScanResult object containing discovered media files
            
        Raises:
            DirectoryScanError: If directory scanning fails
        """
        start_time = datetime.now()
        self.logger.info(f"Starting media scan of directory: {directory_path}")
        
        directory = Path(directory_path)
        
        # Validate directory
        if not directory.exists():
            raise DirectoryScanError(
                f"Directory does not exist: {directory_path}",
                directory_path=directory_path,
                error_code="DIRECTORY_NOT_FOUND"
            )
        
        if not directory.is_dir():
            raise DirectoryScanError(
                f"Path is not a directory: {directory_path}",
                directory_path=directory_path,
                error_code="NOT_A_DIRECTORY"
            )
        
        # Check directory permissions
        if not os.access(directory_path, os.R_OK):
            raise_permission_error(directory_path, "read")
        
        result = ScanResult()
        
        try:
            # Collect all files to scan
            all_files = []
            
            if self.config.recursive_scan:
                # Recursive scan
                for root, dirs, files in os.walk(directory_path, followlinks=self.config.follow_symlinks):
                    # Filter out hidden directories if configured
                    if self.config.skip_hidden_files:
                        dirs[:] = [d for d in dirs if not d.startswith('.')]
                    
                    for file_name in files:
                        file_path = os.path.join(root, file_name)
                        all_files.append(file_path)
            else:
                # Non-recursive scan
                try:
                    for item in directory.iterdir():
                        if item.is_file():
                            all_files.append(str(item))
                except PermissionError:
                    raise_permission_error(directory_path, "list")
            
            # Filter media files
            media_files = []
            for file_path in all_files:
                if self.is_media_file(file_path) and not self.should_exclude_file(file_path):
                    media_files.append(file_path)
                else:
                    result.skipped_files.append(file_path)
            
            result.total_files_scanned = len(all_files)
            total_media_files = len(media_files)
            
            self.logger.info(
                f"Found {total_media_files} media files out of {len(all_files)} total files"
            )
            
            # Process each media file
            for i, file_path in enumerate(media_files):
                try:
                    # Update progress
                    if progress_callback:
                        progress_callback(i + 1, total_media_files)
                    
                    # Validate file
                    if self.config.verify_file_integrity:
                        self.validate_file_integrity(file_path)
                    
                    # Get file stats
                    file_stat = Path(file_path).stat()
                    file_size = file_stat.st_size
                    created_at = datetime.fromtimestamp(file_stat.st_ctime)
                    modified_at = datetime.fromtimestamp(file_stat.st_mtime)
                    
                    # Extract series/episode information
                    series_name, season, episode, title = self.extract_series_info(file_path)
                    
                    # Extract year for movies
                    year = None
                    if not season and not episode:  # Likely a movie
                        year_match = re.search(r'\b(19|20)\d{2}\b', Path(file_path).name)
                        if year_match:
                            year = int(year_match.group())
                    
                    # Calculate file hash if requested
                    file_hash = None
                    if calculate_hashes:
                        try:
                            file_hash = self.calculate_file_hash(file_path)
                        except FileValidationError as e:
                            self.logger.warning(f"Failed to calculate hash for {file_path}: {e}")
                    
                    # Extract video metadata if requested
                    video_metadata = None
                    if extract_metadata:
                        try:
                            video_metadata = self.video_processor.extract_metadata(file_path)
                        except Exception as e:
                            self.logger.warning(f"Failed to extract metadata for {file_path}: {e}")
                            result.errors.append({
                                "file_path": file_path,
                                "error_type": "metadata_extraction",
                                "error_message": str(e),
                            })
                    
                    # Create media file object
                    media_file = MediaFile(
                        file_path=file_path,
                        file_size_bytes=file_size,
                        created_at=created_at,
                        modified_at=modified_at,
                        series_name=series_name,
                        season=season,
                        episode=episode,
                        title=title,
                        year=year,
                        file_hash=file_hash,
                        video_metadata=video_metadata,
                    )
                    
                    result.media_files.append(media_file)
                    result.total_size_bytes += file_size
                    
                    self.logger.debug(f"Processed media file: {file_path}")
                    
                except Exception as e:
                    self.logger.error(f"Error processing file {file_path}: {e}")
                    result.errors.append({
                        "file_path": file_path,
                        "error_type": "file_processing",
                        "error_message": str(e),
                    })
            
            # Calculate scan duration
            end_time = datetime.now()
            result.scan_duration_seconds = (end_time - start_time).total_seconds()
            
            self.logger.info(
                f"Media scan completed: {len(result.media_files)} files processed, "
                f"{len(result.errors)} errors, {result.scan_duration_seconds:.2f}s"
            )
            
            return result
            
        except Exception as e:
            if isinstance(e, DirectoryScanError):
                raise
            
            raise DirectoryScanError(
                f"Directory scan failed: {str(e)}",
                directory_path=directory_path,
                error_code="SCAN_FAILED",
                original_error=e
            )
    
    def find_duplicate_files(self, media_files: List[MediaFile]) -> Dict[str, List[MediaFile]]:
        """Find duplicate files based on file hash.
        
        Args:
            media_files: List of media files to check
            
        Returns:
            Dictionary mapping hash to list of duplicate files
        """
        duplicates = {}
        hash_to_files = {}
        
        # Group files by hash
        for media_file in media_files:
            if media_file.file_hash:
                if media_file.file_hash not in hash_to_files:
                    hash_to_files[media_file.file_hash] = []
                hash_to_files[media_file.file_hash].append(media_file)
        
        # Find duplicates (hashes with multiple files)
        for file_hash, files in hash_to_files.items():
            if len(files) > 1:
                duplicates[file_hash] = files
        
        self.logger.info(f"Found {len(duplicates)} sets of duplicate files")
        return duplicates
    
    def organize_by_series(self, media_files: List[MediaFile]) -> Dict[str, List[MediaFile]]:
        """Organize media files by series.
        
        Args:
            media_files: List of media files
            
        Returns:
            Dictionary mapping series name to list of episodes
        """
        series_map = {}
        
        for media_file in media_files:
            if media_file.series_name:
                if media_file.series_name not in series_map:
                    series_map[media_file.series_name] = []
                series_map[media_file.series_name].append(media_file)
        
        # Sort episodes within each series
        for series_name in series_map:
            series_map[series_name].sort(
                key=lambda mf: (mf.season or 0, mf.episode or 0)
            )
        
        return series_map