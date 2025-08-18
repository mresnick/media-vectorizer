"""Vector database configuration for ChromaDB integration.

This module provides configuration classes for ChromaDB vector database
including collection schemas, search parameters, and performance settings.
"""

import logging
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator

from src.utils.logging import get_logger

logger = get_logger(__name__)


class DistanceMetric(str, Enum):
    """Supported distance metrics for vector similarity."""
    
    COSINE = "cosine"
    L2 = "l2"
    IP = "ip"  # Inner product


class CollectionType(str, Enum):
    """Vector collection types."""
    
    IMAGE = "media_images"
    TEXT = "media_text"


class VectorCollectionConfig(BaseModel):
    """Configuration for a vector collection."""
    
    name: str = Field(description="Collection name")
    embedding_dimension: int = Field(
        ge=1,
        le=4096,
        description="Embedding vector dimension"
    )
    distance_metric: DistanceMetric = Field(
        default=DistanceMetric.COSINE,
        description="Distance metric for similarity calculation"
    )
    metadata_schema: Dict[str, str] = Field(
        default_factory=dict,
        description="Metadata field schema"
    )
    max_elements: Optional[int] = Field(
        default=None,
        ge=1,
        description="Maximum number of elements in collection"
    )
    
    @field_validator("metadata_schema")
    @classmethod
    def validate_metadata_schema(cls, v):
        """Validate metadata schema format."""
        allowed_types = {"str", "int", "float", "bool"}
        for field_name, field_type in v.items():
            if field_type not in allowed_types:
                raise ValueError(f"Unsupported metadata type '{field_type}' for field '{field_name}'")
        return v


class ImageCollectionConfig(VectorCollectionConfig):
    """Configuration for image embedding collection."""
    
    name: str = Field(default=CollectionType.IMAGE.value)
    embedding_dimension: int = Field(
        default=512,
        ge=1,
        le=4096,
        description="Embedding vector dimension"
    )  # CLIP ViT-B/32 default
    metadata_schema: Dict[str, str] = Field(
        default_factory=lambda: {
            "frame_id": "int",
            "episode_id": "int",
            "series_id": "int",
            "timestamp_ms": "int",
            "file_path": "str",
            "confidence_score": "float"
        }
    )


class TextCollectionConfig(VectorCollectionConfig):
    """Configuration for text embedding collection."""
    
    name: str = Field(default=CollectionType.TEXT.value)
    embedding_dimension: int = Field(
        default=384,
        ge=1,
        le=4096,
        description="Embedding vector dimension"
    )  # all-MiniLM-L6-v2 default
    metadata_schema: Dict[str, str] = Field(
        default_factory=lambda: {
            "dialogue_id": "int",
            "episode_id": "int",
            "series_id": "int",
            "start_time_ms": "int",
            "end_time_ms": "int",
            "speaker": "str",
            "text_content": "str"
        }
    )


class SearchConfig(BaseModel):
    """Configuration for vector search operations."""
    
    default_k: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Default number of results to return"
    )
    max_k: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="Maximum number of results allowed"
    )
    similarity_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold for results"
    )
    enable_metadata_filtering: bool = Field(
        default=True,
        description="Enable metadata-based filtering"
    )
    search_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Search operation timeout"
    )
    
    @field_validator("max_k")
    @classmethod
    def validate_max_k(cls, v, info):
        """Ensure max_k is greater than default_k."""
        if hasattr(info, 'data') and "default_k" in info.data and v < info.data["default_k"]:
            raise ValueError("max_k must be greater than or equal to default_k")
        return v


class BatchConfig(BaseModel):
    """Configuration for batch operations."""
    
    insert_batch_size: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="Batch size for inserting embeddings"
    )
    search_batch_size: int = Field(
        default=50,
        ge=1,
        le=1000,
        description="Batch size for search operations"
    )
    max_concurrent_operations: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Maximum concurrent batch operations"
    )
    retry_attempts: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Number of retry attempts for failed operations"
    )
    retry_delay_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
        description="Delay between retry attempts"
    )


class PerformanceConfig(BaseModel):
    """Configuration for performance optimization."""
    
    enable_indexing: bool = Field(
        default=True,
        description="Enable automatic indexing for faster search"
    )
    index_rebuild_threshold: int = Field(
        default=10000,
        ge=100,
        description="Number of new items before rebuilding index"
    )
    memory_limit_mb: Optional[int] = Field(
        default=None,
        ge=100,
        description="Memory limit for ChromaDB in MB"
    )
    enable_compression: bool = Field(
        default=True,
        description="Enable embedding compression"
    )
    cache_size: int = Field(
        default=1000,
        ge=0,
        description="Number of recent queries to cache"
    )
    enable_parallel_processing: bool = Field(
        default=True,
        description="Enable parallel processing for batch operations"
    )


class ConnectionConfig(BaseModel):
    """Configuration for ChromaDB connection."""
    
    persist_directory: Path = Field(
        description="Directory for persistent storage"
    )
    host: Optional[str] = Field(
        default=None,
        description="ChromaDB server host (for remote connections)"
    )
    port: Optional[int] = Field(
        default=None,
        ge=1,
        le=65535,
        description="ChromaDB server port (for remote connections)"
    )
    auth_token: Optional[str] = Field(
        default=None,
        description="Authentication token for remote connections"
    )
    ssl_enabled: bool = Field(
        default=False,
        description="Enable SSL for remote connections"
    )
    connection_timeout: int = Field(
        default=30,
        ge=1,
        le=300,
        description="Connection timeout in seconds"
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum connection retry attempts"
    )
    
    @field_validator("persist_directory")
    @classmethod
    def validate_persist_directory(cls, v):
        """Ensure persist directory exists."""
        if v:
            v.mkdir(parents=True, exist_ok=True)
        return v
    
    @property
    def is_remote(self) -> bool:
        """Check if this is a remote connection configuration."""
        return self.host is not None and self.port is not None


class VectorDatabaseConfig(BaseModel):
    """Main vector database configuration."""
    
    connection: ConnectionConfig = Field(description="Connection configuration")
    image_collection: ImageCollectionConfig = Field(
        default_factory=ImageCollectionConfig,
        description="Image embedding collection configuration"
    )
    text_collection: TextCollectionConfig = Field(
        default_factory=TextCollectionConfig,
        description="Text embedding collection configuration"
    )
    search: SearchConfig = Field(
        default_factory=SearchConfig,
        description="Search operation configuration"
    )
    batch: BatchConfig = Field(
        default_factory=BatchConfig,
        description="Batch operation configuration"
    )
    performance: PerformanceConfig = Field(
        default_factory=PerformanceConfig,
        description="Performance optimization configuration"
    )
    
    class Config:
        """Pydantic configuration."""
        use_enum_values = True
        validate_assignment = True
    
    def get_collection_config(self, collection_type: CollectionType) -> VectorCollectionConfig:
        """Get configuration for a specific collection type.
        
        Args:
            collection_type: Type of collection
            
        Returns:
            Collection configuration
            
        Raises:
            ValueError: If collection type is not supported
        """
        if collection_type == CollectionType.IMAGE:
            return self.image_collection
        elif collection_type == CollectionType.TEXT:
            return self.text_collection
        else:
            raise ValueError(f"Unsupported collection type: {collection_type}")
    
    def validate_embedding_dimension(self, collection_type: CollectionType, dimension: int) -> bool:
        """Validate embedding dimension for a collection.
        
        Args:
            collection_type: Type of collection
            dimension: Embedding dimension to validate
            
        Returns:
            True if dimension is valid
            
        Raises:
            ValueError: If dimension doesn't match collection configuration
        """
        config = self.get_collection_config(collection_type)
        if dimension != config.embedding_dimension:
            raise ValueError(
                f"Embedding dimension mismatch for {collection_type.value}: "
                f"expected {config.embedding_dimension}, got {dimension}"
            )
        return True


def create_default_config(persist_directory: Union[str, Path], series_name: Optional[str] = None) -> VectorDatabaseConfig:
    """Create default vector database configuration with optional series-specific collection names.
    
    Args:
        persist_directory: Directory for persistent storage
        series_name: Optional series name for collection isolation
        
    Returns:
        Default vector database configuration
        
    Example:
        >>> config = create_default_config("/path/to/chroma/db", "Star Trek TNG")
        >>> print(f"Image collection: {config.image_collection.name}")
    """
    connection_config = ConnectionConfig(persist_directory=Path(persist_directory))
    
    # Create series-specific collection names if series_name is provided
    if series_name:
        # Sanitize series name for collection naming
        sanitized_series = series_name.replace(" ", "_").replace(":", "_").replace("/", "_").replace("\\", "_")
        image_collection = ImageCollectionConfig(name=f"images_{sanitized_series}")
        text_collection = TextCollectionConfig(name=f"text_{sanitized_series}")
    else:
        image_collection = ImageCollectionConfig()
        text_collection = TextCollectionConfig()
    
    return VectorDatabaseConfig(
        connection=connection_config,
        image_collection=image_collection,
        text_collection=text_collection,
        search=SearchConfig(),
        batch=BatchConfig(),
        performance=PerformanceConfig()
    )


def create_remote_config(
    host: str,
    port: int,
    persist_directory: Union[str, Path],
    auth_token: Optional[str] = None,
    ssl_enabled: bool = False
) -> VectorDatabaseConfig:
    """Create configuration for remote ChromaDB connection.
    
    Args:
        host: ChromaDB server host
        port: ChromaDB server port
        persist_directory: Local directory for caching
        auth_token: Optional authentication token
        ssl_enabled: Whether to use SSL
        
    Returns:
        Remote vector database configuration
        
    Example:
        >>> config = create_remote_config("localhost", 8000, "/cache/dir")
        >>> print(f"Remote connection: {config.connection.is_remote}")
    """
    connection_config = ConnectionConfig(
        persist_directory=Path(persist_directory),
        host=host,
        port=port,
        auth_token=auth_token,
        ssl_enabled=ssl_enabled
    )
    
    return VectorDatabaseConfig(
        connection=connection_config,
        image_collection=ImageCollectionConfig(),
        text_collection=TextCollectionConfig(),
        search=SearchConfig(),
        batch=BatchConfig(),
        performance=PerformanceConfig()
    )


def validate_config(config: VectorDatabaseConfig) -> bool:
    """Validate vector database configuration.
    
    Args:
        config: Configuration to validate
        
    Returns:
        True if configuration is valid
        
    Raises:
        ValueError: If configuration is invalid
    """
    # Validate collection names are unique
    if config.image_collection.name == config.text_collection.name:
        raise ValueError("Image and text collections must have different names")
    
    # Validate embedding dimensions are positive
    if config.image_collection.embedding_dimension <= 0:
        raise ValueError("Image embedding dimension must be positive")
    
    if config.text_collection.embedding_dimension <= 0:
        raise ValueError("Text embedding dimension must be positive")
    
    # Validate search configuration
    if config.search.similarity_threshold < 0 or config.search.similarity_threshold > 1:
        raise ValueError("Similarity threshold must be between 0 and 1")
    
    # Validate batch configuration
    if config.batch.insert_batch_size <= 0:
        raise ValueError("Insert batch size must be positive")
    
    # Validate connection configuration
    # Check for incomplete remote configuration (host without port or port without host)
    has_host = config.connection.host is not None
    has_port = config.connection.port is not None
    
    if has_host and not has_port:
        raise ValueError("Remote connection requires both host and port")
    elif has_port and not has_host:
        raise ValueError("Remote connection requires both host and port")
    
    logger.info("Vector database configuration validated successfully")
    return True


# Default configurations for common use cases
DEFAULT_LOCAL_CONFIG = create_default_config(Path.home() / ".cache" / "media-vectorizer" / "chroma")

# Configuration for high-performance scenarios
HIGH_PERFORMANCE_CONFIG = VectorDatabaseConfig(
    connection=ConnectionConfig(persist_directory=Path.home() / ".cache" / "media-vectorizer" / "chroma"),
    image_collection=ImageCollectionConfig(),
    text_collection=TextCollectionConfig(),
    search=SearchConfig(default_k=20, max_k=500),
    batch=BatchConfig(
        insert_batch_size=500,
        search_batch_size=100,
        max_concurrent_operations=8
    ),
    performance=PerformanceConfig(
        enable_indexing=True,
        index_rebuild_threshold=5000,
        cache_size=5000,
        enable_parallel_processing=True
    )
)

logger.info("Vector database configuration module loaded successfully")