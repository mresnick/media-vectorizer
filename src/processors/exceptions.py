"""Custom exceptions for Media Vectorizer processing operations.

This module defines specific exception classes for different types of
processing errors that can occur during media processing operations.
"""

from typing import Optional


class MediaProcessingError(Exception):
    """Base exception for all media processing errors.
    
    This is the base class for all processing-related exceptions.
    It provides common functionality for error handling and logging.
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Optional[str] = None,
        error_code: Optional[str] = None,
        original_error: Optional[Exception] = None
    ):
        """Initialize media processing error.
        
        Args:
            message: Human-readable error message
            file_path: Path to the file that caused the error
            error_code: Optional error code for programmatic handling
            original_error: Original exception that caused this error
        """
        super().__init__(message)
        self.message = message
        self.file_path = file_path
        self.error_code = error_code
        self.original_error = original_error
    
    def __str__(self) -> str:
        """Return formatted error message."""
        parts = [self.message]
        
        if self.file_path:
            parts.append(f"File: {self.file_path}")
        
        if self.error_code:
            parts.append(f"Code: {self.error_code}")
        
        if self.original_error:
            parts.append(f"Caused by: {str(self.original_error)}")
        
        return " | ".join(parts)


class VideoProcessingError(MediaProcessingError):
    """Exception raised when video processing operations fail.
    
    This includes errors during frame extraction, video metadata reading,
    video format validation, and other video-specific operations.
    """
    pass


class VideoExtractionError(VideoProcessingError):
    """Exception raised when video frame extraction fails.
    
    This is a specific type of video processing error that occurs
    during the frame extraction process.
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Optional[str] = None,
        timestamp_ms: Optional[int] = None,
        frame_number: Optional[int] = None,
        **kwargs
    ):
        """Initialize video extraction error.
        
        Args:
            message: Human-readable error message
            file_path: Path to the video file
            timestamp_ms: Timestamp where extraction failed
            frame_number: Frame number where extraction failed
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, file_path, **kwargs)
        self.timestamp_ms = timestamp_ms
        self.frame_number = frame_number
    
    def __str__(self) -> str:
        """Return formatted error message with extraction details."""
        base_message = super().__str__()
        
        details = []
        if self.timestamp_ms is not None:
            details.append(f"Timestamp: {self.timestamp_ms}ms")
        if self.frame_number is not None:
            details.append(f"Frame: {self.frame_number}")
        
        if details:
            return f"{base_message} | {' | '.join(details)}"
        
        return base_message


class VideoFormatError(VideoProcessingError):
    """Exception raised when video format is unsupported or invalid.
    
    This occurs when trying to process videos with unsupported formats,
    corrupted files, or files with invalid metadata.
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Optional[str] = None,
        detected_format: Optional[str] = None,
        supported_formats: Optional[list] = None,
        **kwargs
    ):
        """Initialize video format error.
        
        Args:
            message: Human-readable error message
            file_path: Path to the video file
            detected_format: The format that was detected
            supported_formats: List of supported formats
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, file_path, **kwargs)
        self.detected_format = detected_format
        self.supported_formats = supported_formats or []


class SubtitleProcessingError(MediaProcessingError):
    """Exception raised when subtitle processing operations fail.
    
    This includes errors during subtitle extraction, parsing,
    text cleaning, and speaker identification.
    """
    pass


class SubtitleExtractionError(SubtitleProcessingError):
    """Exception raised when subtitle extraction fails.
    
    This occurs when extracting subtitles from video files or
    when reading external subtitle files.
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Optional[str] = None,
        subtitle_track: Optional[int] = None,
        subtitle_format: Optional[str] = None,
        **kwargs
    ):
        """Initialize subtitle extraction error.
        
        Args:
            message: Human-readable error message
            file_path: Path to the file
            subtitle_track: Subtitle track number that failed
            subtitle_format: Format of the subtitle file
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, file_path, **kwargs)
        self.subtitle_track = subtitle_track
        self.subtitle_format = subtitle_format


class SubtitleParsingError(SubtitleProcessingError):
    """Exception raised when subtitle parsing fails.
    
    This occurs when parsing subtitle files with invalid format,
    corrupted timing information, or encoding issues.
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Optional[str] = None,
        line_number: Optional[int] = None,
        encoding: Optional[str] = None,
        **kwargs
    ):
        """Initialize subtitle parsing error.
        
        Args:
            message: Human-readable error message
            file_path: Path to the subtitle file
            line_number: Line number where parsing failed
            encoding: Character encoding used
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, file_path, **kwargs)
        self.line_number = line_number
        self.encoding = encoding


class MediaScannerError(MediaProcessingError):
    """Exception raised when media scanning operations fail.
    
    This includes errors during directory scanning, file validation,
    and metadata extraction from file paths.
    """
    pass


class DirectoryScanError(MediaScannerError):
    """Exception raised when directory scanning fails.
    
    This occurs when scanning directories for media files,
    including permission errors and invalid paths.
    """
    
    def __init__(
        self, 
        message: str, 
        directory_path: Optional[str] = None,
        permission_error: bool = False,
        **kwargs
    ):
        """Initialize directory scan error.
        
        Args:
            message: Human-readable error message
            directory_path: Path to the directory that failed
            permission_error: Whether this was a permission error
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, directory_path, **kwargs)
        self.directory_path = directory_path
        self.permission_error = permission_error


class FileValidationError(MediaScannerError):
    """Exception raised when file validation fails.
    
    This occurs when validating media files for integrity,
    format support, or other validation criteria.
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Optional[str] = None,
        validation_type: Optional[str] = None,
        expected_value: Optional[str] = None,
        actual_value: Optional[str] = None,
        **kwargs
    ):
        """Initialize file validation error.
        
        Args:
            message: Human-readable error message
            file_path: Path to the file that failed validation
            validation_type: Type of validation that failed
            expected_value: Expected value for validation
            actual_value: Actual value found
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, file_path, **kwargs)
        self.validation_type = validation_type
        self.expected_value = expected_value
        self.actual_value = actual_value


class ProcessingTimeoutError(MediaProcessingError):
    """Exception raised when processing operations timeout.
    
    This occurs when processing takes longer than the configured
    maximum time limit.
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        operation: Optional[str] = None,
        **kwargs
    ):
        """Initialize processing timeout error.
        
        Args:
            message: Human-readable error message
            file_path: Path to the file being processed
            timeout_seconds: Timeout limit that was exceeded
            operation: Name of the operation that timed out
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, file_path, **kwargs)
        self.timeout_seconds = timeout_seconds
        self.operation = operation


class InsufficientResourcesError(MediaProcessingError):
    """Exception raised when system resources are insufficient.
    
    This occurs when there's not enough memory, disk space,
    or other system resources to complete processing.
    """
    
    def __init__(
        self, 
        message: str, 
        resource_type: Optional[str] = None,
        required_amount: Optional[str] = None,
        available_amount: Optional[str] = None,
        **kwargs
    ):
        """Initialize insufficient resources error.
        
        Args:
            message: Human-readable error message
            resource_type: Type of resource that's insufficient
            required_amount: Amount of resource required
            available_amount: Amount of resource available
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, **kwargs)
        self.resource_type = resource_type
        self.required_amount = required_amount
        self.available_amount = available_amount


class ConfigurationError(MediaProcessingError):
    """Exception raised when configuration is invalid.
    
    This occurs when processing configuration contains invalid
    values or missing required settings.
    """
    
    def __init__(
        self, 
        message: str, 
        config_key: Optional[str] = None,
        config_value: Optional[str] = None,
        **kwargs
    ):
        """Initialize configuration error.
        
        Args:
            message: Human-readable error message
            config_key: Configuration key that's invalid
            config_value: Invalid configuration value
            **kwargs: Additional arguments passed to parent
        """
        super().__init__(message, **kwargs)
        self.config_key = config_key
        self.config_value = config_value


# Convenience functions for common error scenarios
def raise_video_format_error(file_path: str, detected_format: str, supported_formats: list):
    """Raise a video format error with standard message."""
    message = f"Unsupported video format '{detected_format}'. Supported formats: {', '.join(supported_formats)}"
    raise VideoFormatError(
        message=message,
        file_path=file_path,
        detected_format=detected_format,
        supported_formats=supported_formats,
        error_code="UNSUPPORTED_FORMAT"
    )


def raise_extraction_timeout_error(file_path: str, timeout_seconds: int, operation: str = "frame_extraction"):
    """Raise a processing timeout error for extraction operations."""
    message = f"Processing timeout after {timeout_seconds} seconds during {operation}"
    raise ProcessingTimeoutError(
        message=message,
        file_path=file_path,
        timeout_seconds=timeout_seconds,
        operation=operation,
        error_code="PROCESSING_TIMEOUT"
    )


def raise_insufficient_disk_space_error(required_mb: int, available_mb: int):
    """Raise an insufficient resources error for disk space."""
    message = f"Insufficient disk space: {required_mb}MB required, {available_mb}MB available"
    raise InsufficientResourcesError(
        message=message,
        resource_type="disk_space",
        required_amount=f"{required_mb}MB",
        available_amount=f"{available_mb}MB",
        error_code="INSUFFICIENT_DISK_SPACE"
    )


def raise_permission_error(file_path: str, operation: str = "read"):
    """Raise a directory scan error for permission issues."""
    message = f"Permission denied: cannot {operation} {file_path}"
    raise DirectoryScanError(
        message=message,
        directory_path=file_path,
        permission_error=True,
        error_code="PERMISSION_DENIED"
    )