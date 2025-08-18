"""Configuration management for Media Vectorizer.

This module provides centralized configuration management using environment
variables with sensible defaults and validation.
"""

import os
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class ProcessingConfig(BaseSettings):
    """Media processing configuration settings."""
    
    media_path: Path = Field(
        default=Path("./media"),
        env="MEDIA_PATH",
        description="Path to media files directory"
    )
    frames_path: Path = Field(
        default=Path("./frames"),
        env="FRAMES_PATH",
        description="Path to extracted frames directory"
    )
    frame_interval: int = Field(
        default=5,
        env="FRAME_EXTRACTION_INTERVAL",
        description="Frame extraction interval in seconds"
    )
    batch_size: int = Field(
        default=32,
        env="BATCH_SIZE",
        description="Processing batch size"
    )
    max_workers: int = Field(
        default=4,
        env="MAX_WORKERS",
        description="Maximum number of worker processes"
    )
    max_video_size_mb: int = Field(
        default=10000,
        env="MAX_VIDEO_SIZE_MB",
        description="Maximum video file size in MB"
    )
    max_processing_time: int = Field(
        default=3600,
        env="MAX_PROCESSING_TIME_SECONDS",
        description="Maximum processing time in seconds"
    )
    cleanup_temp_files: bool = Field(
        default=True,
        env="CLEANUP_TEMP_FILES",
        description="Clean up temporary files after processing"
    )
    
    @field_validator("media_path", "frames_path")
    @classmethod
    def validate_paths(cls, v):
        """Ensure paths exist or can be created."""
        path = Path(v)
        path.mkdir(parents=True, exist_ok=True)
        return path


class ModelConfig(BaseSettings):
    """AI model configuration settings."""
    
    clip_model: str = Field(
        default="ViT-B/32",
        env="CLIP_MODEL",
        description="CLIP model variant to use"
    )
    sentence_model: str = Field(
        default="all-MiniLM-L6-v2",
        env="SENTENCE_MODEL",
        description="Sentence transformer model to use"
    )
    device: str = Field(
        default="cuda",
        env="DEVICE",
        description="Device to use for model inference (cuda/cpu)"
    )
    model_cache_dir: Path = Field(
        default=Path("./.cache/models"),
        env="MODEL_CACHE_DIR",
        description="Directory to cache downloaded models"
    )
    enable_gpu: bool = Field(
        default=True,
        env="ENABLE_GPU",
        description="Enable GPU acceleration if available"
    )
    
    @field_validator("model_cache_dir")
    @classmethod
    def validate_cache_dir(cls, v):
        """Ensure cache directory exists."""
        path = Path(v)
        path.mkdir(parents=True, exist_ok=True)
        return path


class VectorDatabaseConfig(BaseSettings):
    """Vector database configuration settings."""
    
    persist_directory: Path = Field(
        default=Path("./chroma"),
        env="CHROMA_PERSIST_DIRECTORY",
        description="ChromaDB persistence directory"
    )
    base_directory: Optional[Path] = Field(
        default=None,
        env="CHROMA_BASE_DIRECTORY",
        description="Optional base directory for all ChromaDB databases"
    )
    vector_dimension: int = Field(
        default=512,
        env="VECTOR_DIMENSION",
        description="Vector embedding dimension"
    )
    max_search_results: int = Field(
        default=100,
        env="MAX_SEARCH_RESULTS",
        description="Maximum number of search results to return"
    )
    
    @field_validator("persist_directory", "base_directory")
    @classmethod
    def validate_persist_dir(cls, v):
        """Ensure persistence directory exists."""
        if v:
            path = Path(v)
            path.mkdir(parents=True, exist_ok=True)
            return path
        return v
    
    def get_effective_base_directory(self) -> Path:
        """Get the effective base directory, preferring base_directory over persist_directory."""
        return self.base_directory or self.persist_directory




class LoggingConfig(BaseSettings):
    """Logging configuration settings."""
    
    level: str = Field(
        default="INFO",
        env="LOG_LEVEL",
        description="Logging level"
    )
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        env="LOG_FORMAT",
        description="Log message format"
    )
    file: Optional[Path] = Field(
        default=None,
        env="LOG_FILE",
        description="Log file path (optional)"
    )
    
    @field_validator("file")
    @classmethod
    def validate_log_file(cls, v):
        """Ensure log file directory exists."""
        if v:
            path = Path(v)
            path.parent.mkdir(parents=True, exist_ok=True)
        return v


class SecurityConfig(BaseSettings):
    """Security configuration settings."""
    
    secret_key: str = Field(
        default="your-secret-key-here",
        env="SECRET_KEY",
        description="Secret key for cryptographic operations"
    )


class Settings(BaseSettings):
    """Main application settings."""
    
    # Environment
    debug: bool = Field(
        default=False,
        env="DEBUG",
        description="Enable debug mode"
    )
    testing: bool = Field(
        default=False,
        env="TESTING",
        description="Enable testing mode"
    )
    environment: str = Field(
        default="production",
        env="ENVIRONMENT",
        description="Application environment"
    )
    
    # Configuration sections
    processing: ProcessingConfig = ProcessingConfig()
    models: ModelConfig = ModelConfig()
    vector_db: VectorDatabaseConfig = VectorDatabaseConfig()
    logging: LoggingConfig = LoggingConfig()
    security: SecurityConfig = SecurityConfig()
    
    class Config:
        """Pydantic configuration."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()