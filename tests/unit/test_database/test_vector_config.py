"""Unit tests for vector database configuration.

This module tests the vector database configuration classes and validation logic.
"""

import pytest
from pathlib import Path
from pydantic import ValidationError

from src.database.vector_config import (
    CollectionType,
    DistanceMetric,
    VectorDatabaseConfig,
    ImageCollectionConfig,
    TextCollectionConfig,
    SearchConfig,
    BatchConfig,
    PerformanceConfig,
    ConnectionConfig,
    create_default_config,
    create_remote_config,
    validate_config,
    DEFAULT_LOCAL_CONFIG,
    HIGH_PERFORMANCE_CONFIG,
)

# Import fixtures
from tests.unit.test_database.vector_fixtures import temp_chroma_dir, vector_config


class TestVectorCollectionConfig:
    """Test vector collection configuration."""
    
    def test_image_collection_config_defaults(self):
        """Test image collection config with default values."""
        config = ImageCollectionConfig()
        
        assert config.name == CollectionType.IMAGE.value
        assert config.embedding_dimension == 512
        assert config.distance_metric == DistanceMetric.COSINE
        assert "frame_id" in config.metadata_schema
        assert "episode_id" in config.metadata_schema
        assert "series_id" in config.metadata_schema
    
    def test_text_collection_config_defaults(self):
        """Test text collection config with default values."""
        config = TextCollectionConfig()
        
        assert config.name == CollectionType.TEXT.value
        assert config.embedding_dimension == 384
        assert config.distance_metric == DistanceMetric.COSINE
        assert "dialogue_id" in config.metadata_schema
        assert "episode_id" in config.metadata_schema
        assert "series_id" in config.metadata_schema
    
    def test_custom_collection_config(self):
        """Test custom collection configuration."""
        config = ImageCollectionConfig(
            embedding_dimension=768,
            distance_metric=DistanceMetric.L2,
            max_elements=10000
        )
        
        assert config.embedding_dimension == 768
        assert config.distance_metric == DistanceMetric.L2
        assert config.max_elements == 10000
    
    def test_invalid_embedding_dimension(self):
        """Test validation of invalid embedding dimensions."""
        with pytest.raises(ValidationError):
            ImageCollectionConfig(embedding_dimension=0)
        
        with pytest.raises(ValidationError):
            ImageCollectionConfig(embedding_dimension=-1)
        
        with pytest.raises(ValidationError):
            ImageCollectionConfig(embedding_dimension=5000)  # Too large
    
    def test_invalid_metadata_schema(self):
        """Test validation of invalid metadata schema."""
        with pytest.raises(ValidationError):
            ImageCollectionConfig(
                metadata_schema={"field1": "invalid_type"}
            )


class TestSearchConfig:
    """Test search configuration."""
    
    def test_search_config_defaults(self):
        """Test search config with default values."""
        config = SearchConfig()
        
        assert config.default_k == 10
        assert config.max_k == 100
        assert config.similarity_threshold == 0.7
        assert config.enable_metadata_filtering is True
        assert config.search_timeout_seconds == 30
    
    def test_custom_search_config(self):
        """Test custom search configuration."""
        config = SearchConfig(
            default_k=20,
            max_k=500,
            similarity_threshold=0.8,
            enable_metadata_filtering=False
        )
        
        assert config.default_k == 20
        assert config.max_k == 500
        assert config.similarity_threshold == 0.8
        assert config.enable_metadata_filtering is False
    
    def test_invalid_k_values(self):
        """Test validation of invalid k values."""
        with pytest.raises(ValidationError):
            SearchConfig(default_k=0)
        
        with pytest.raises(ValidationError):
            SearchConfig(max_k=0)
        
        with pytest.raises(ValidationError):
            SearchConfig(default_k=50, max_k=25)  # max_k < default_k
    
    def test_invalid_similarity_threshold(self):
        """Test validation of invalid similarity threshold."""
        with pytest.raises(ValidationError):
            SearchConfig(similarity_threshold=-0.1)
        
        with pytest.raises(ValidationError):
            SearchConfig(similarity_threshold=1.1)


class TestBatchConfig:
    """Test batch configuration."""
    
    def test_batch_config_defaults(self):
        """Test batch config with default values."""
        config = BatchConfig()
        
        assert config.insert_batch_size == 100
        assert config.search_batch_size == 50
        assert config.max_concurrent_operations == 4
        assert config.retry_attempts == 3
        assert config.retry_delay_seconds == 1.0
    
    def test_custom_batch_config(self):
        """Test custom batch configuration."""
        config = BatchConfig(
            insert_batch_size=500,
            search_batch_size=100,
            max_concurrent_operations=8,
            retry_attempts=5,
            retry_delay_seconds=2.0
        )
        
        assert config.insert_batch_size == 500
        assert config.search_batch_size == 100
        assert config.max_concurrent_operations == 8
        assert config.retry_attempts == 5
        assert config.retry_delay_seconds == 2.0
    
    def test_invalid_batch_sizes(self):
        """Test validation of invalid batch sizes."""
        with pytest.raises(ValidationError):
            BatchConfig(insert_batch_size=0)
        
        with pytest.raises(ValidationError):
            BatchConfig(search_batch_size=0)
        
        with pytest.raises(ValidationError):
            BatchConfig(max_concurrent_operations=0)


class TestPerformanceConfig:
    """Test performance configuration."""
    
    def test_performance_config_defaults(self):
        """Test performance config with default values."""
        config = PerformanceConfig()
        
        assert config.enable_indexing is True
        assert config.index_rebuild_threshold == 10000
        assert config.memory_limit_mb is None
        assert config.enable_compression is True
        assert config.cache_size == 1000
        assert config.enable_parallel_processing is True
    
    def test_custom_performance_config(self):
        """Test custom performance configuration."""
        config = PerformanceConfig(
            enable_indexing=False,
            index_rebuild_threshold=5000,
            memory_limit_mb=2048,
            enable_compression=False,
            cache_size=5000,
            enable_parallel_processing=False
        )
        
        assert config.enable_indexing is False
        assert config.index_rebuild_threshold == 5000
        assert config.memory_limit_mb == 2048
        assert config.enable_compression is False
        assert config.cache_size == 5000
        assert config.enable_parallel_processing is False
    
    def test_invalid_memory_limit(self):
        """Test validation of invalid memory limit."""
        with pytest.raises(ValidationError):
            PerformanceConfig(memory_limit_mb=50)  # Too small


class TestConnectionConfig:
    """Test connection configuration."""
    
    def test_local_connection_config(self, temp_chroma_dir):
        """Test local connection configuration."""
        config = ConnectionConfig(persist_directory=temp_chroma_dir)
        
        assert config.persist_directory == temp_chroma_dir
        assert config.host is None
        assert config.port is None
        assert config.is_remote is False
        assert config.ssl_enabled is False
        assert config.connection_timeout == 30
    
    def test_remote_connection_config(self, temp_chroma_dir):
        """Test remote connection configuration."""
        config = ConnectionConfig(
            persist_directory=temp_chroma_dir,
            host="localhost",
            port=8000,
            auth_token="test-token",
            ssl_enabled=True
        )
        
        assert config.persist_directory == temp_chroma_dir
        assert config.host == "localhost"
        assert config.port == 8000
        assert config.auth_token == "test-token"
        assert config.is_remote is True
        assert config.ssl_enabled is True
    
    def test_invalid_port(self, temp_chroma_dir):
        """Test validation of invalid port."""
        with pytest.raises(ValidationError):
            ConnectionConfig(
                persist_directory=temp_chroma_dir,
                host="localhost",
                port=0
            )
        
        with pytest.raises(ValidationError):
            ConnectionConfig(
                persist_directory=temp_chroma_dir,
                host="localhost",
                port=70000
            )
    
    def test_persist_directory_creation(self, tmp_path):
        """Test automatic creation of persist directory."""
        new_dir = tmp_path / "new_chroma_dir"
        assert not new_dir.exists()
        
        config = ConnectionConfig(persist_directory=new_dir)
        assert new_dir.exists()
        assert config.persist_directory == new_dir


class TestVectorDatabaseConfig:
    """Test main vector database configuration."""
    
    def test_default_config(self, temp_chroma_dir):
        """Test default vector database configuration."""
        connection_config = ConnectionConfig(persist_directory=temp_chroma_dir)
        config = VectorDatabaseConfig(connection=connection_config)
        
        assert isinstance(config.image_collection, ImageCollectionConfig)
        assert isinstance(config.text_collection, TextCollectionConfig)
        assert isinstance(config.search, SearchConfig)
        assert isinstance(config.batch, BatchConfig)
        assert isinstance(config.performance, PerformanceConfig)
    
    def test_get_collection_config(self, vector_config):
        """Test getting collection configuration by type."""
        image_config = vector_config.get_collection_config(CollectionType.IMAGE)
        text_config = vector_config.get_collection_config(CollectionType.TEXT)
        
        assert isinstance(image_config, ImageCollectionConfig)
        assert isinstance(text_config, TextCollectionConfig)
        assert image_config.name == CollectionType.IMAGE.value
        assert text_config.name == CollectionType.TEXT.value
    
    def test_get_invalid_collection_config(self, vector_config):
        """Test getting configuration for invalid collection type."""
        with pytest.raises(ValueError, match="Unsupported collection type"):
            vector_config.get_collection_config("invalid_type")
    
    def test_validate_embedding_dimension(self, vector_config):
        """Test embedding dimension validation."""
        # Valid dimensions
        assert vector_config.validate_embedding_dimension(CollectionType.IMAGE, 512)
        assert vector_config.validate_embedding_dimension(CollectionType.TEXT, 384)
        
        # Invalid dimensions
        with pytest.raises(ValueError, match="Embedding dimension mismatch"):
            vector_config.validate_embedding_dimension(CollectionType.IMAGE, 384)
        
        with pytest.raises(ValueError, match="Embedding dimension mismatch"):
            vector_config.validate_embedding_dimension(CollectionType.TEXT, 512)


class TestConfigurationFactories:
    """Test configuration factory functions."""
    
    def test_create_default_config(self, temp_chroma_dir):
        """Test creating default configuration."""
        config = create_default_config(temp_chroma_dir)
        
        assert isinstance(config, VectorDatabaseConfig)
        assert config.connection.persist_directory == temp_chroma_dir
        assert config.connection.is_remote is False
        assert config.image_collection.embedding_dimension == 512
        assert config.text_collection.embedding_dimension == 384
    
    def test_create_remote_config(self, temp_chroma_dir):
        """Test creating remote configuration."""
        config = create_remote_config(
            host="localhost",
            port=8000,
            persist_directory=temp_chroma_dir,
            auth_token="test-token",
            ssl_enabled=True
        )
        
        assert isinstance(config, VectorDatabaseConfig)
        assert config.connection.host == "localhost"
        assert config.connection.port == 8000
        assert config.connection.auth_token == "test-token"
        assert config.connection.ssl_enabled is True
        assert config.connection.is_remote is True
    
    def test_default_local_config(self):
        """Test default local configuration constant."""
        assert isinstance(DEFAULT_LOCAL_CONFIG, VectorDatabaseConfig)
        assert DEFAULT_LOCAL_CONFIG.connection.is_remote is False
    
    def test_high_performance_config(self):
        """Test high performance configuration constant."""
        assert isinstance(HIGH_PERFORMANCE_CONFIG, VectorDatabaseConfig)
        assert HIGH_PERFORMANCE_CONFIG.search.max_k == 500
        assert HIGH_PERFORMANCE_CONFIG.batch.insert_batch_size == 500
        assert HIGH_PERFORMANCE_CONFIG.performance.cache_size == 5000


class TestConfigurationValidation:
    """Test configuration validation."""
    
    def test_validate_valid_config(self, vector_config):
        """Test validation of valid configuration."""
        assert validate_config(vector_config) is True
    
    def test_validate_duplicate_collection_names(self, temp_chroma_dir):
        """Test validation fails with duplicate collection names."""
        connection_config = ConnectionConfig(persist_directory=temp_chroma_dir)
        
        # Create config with same collection names
        image_config = ImageCollectionConfig(name="same_name")
        text_config = TextCollectionConfig(name="same_name")
        
        config = VectorDatabaseConfig(
            connection=connection_config,
            image_collection=image_config,
            text_collection=text_config
        )
        
        with pytest.raises(ValueError, match="must have different names"):
            validate_config(config)
    
    def test_validate_invalid_embedding_dimensions(self, temp_chroma_dir):
        """Test validation fails with invalid embedding dimensions."""
        # Pydantic should catch this during ImageCollectionConfig instantiation
        with pytest.raises(ValidationError):
            ImageCollectionConfig(embedding_dimension=-1)
        
        with pytest.raises(ValidationError):
            ImageCollectionConfig(embedding_dimension=0)
        
        with pytest.raises(ValidationError):
            ImageCollectionConfig(embedding_dimension=5000)  # Too large
    
    def test_validate_invalid_similarity_threshold(self, temp_chroma_dir):
        """Test validation fails with invalid similarity threshold."""
        # Pydantic should catch this during SearchConfig instantiation
        with pytest.raises(ValidationError):
            SearchConfig(similarity_threshold=1.5)
    
    def test_validate_invalid_batch_size(self, temp_chroma_dir):
        """Test validation fails with invalid batch size."""
        # Pydantic should catch this during BatchConfig instantiation
        with pytest.raises(ValidationError):
            BatchConfig(insert_batch_size=0)
    
    def test_validate_incomplete_remote_config(self, temp_chroma_dir):
        """Test validation fails with incomplete remote configuration."""
        connection_config = ConnectionConfig(
            persist_directory=temp_chroma_dir,
            host="localhost"  # Missing port
        )
        
        config = VectorDatabaseConfig(connection=connection_config)
        
        with pytest.raises(ValueError, match="requires both host and port"):
            validate_config(config)


class TestEnumValues:
    """Test enum values and validation."""
    
    def test_distance_metric_values(self):
        """Test distance metric enum values."""
        assert DistanceMetric.COSINE == "cosine"
        assert DistanceMetric.L2 == "l2"
        assert DistanceMetric.IP == "ip"
    
    def test_collection_type_values(self):
        """Test collection type enum values."""
        assert CollectionType.IMAGE == "media_images"
        assert CollectionType.TEXT == "media_text"
    
    def test_enum_in_config(self):
        """Test enum usage in configuration."""
        config = ImageCollectionConfig(distance_metric=DistanceMetric.L2)
        assert config.distance_metric == DistanceMetric.L2
        
        # Test serialization
        config_dict = config.model_dump()
        assert config_dict["distance_metric"] == "l2"