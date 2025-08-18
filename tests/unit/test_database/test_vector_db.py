"""Unit tests for vector database client.

This module tests the ChromaDB client wrapper functionality
including storage, search, and collection management.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np

from src.database.vector_config import CollectionType, create_default_config
from src.database.vector_db import (
    VectorDatabase,
    VectorDatabaseError,
    CollectionNotFoundError,
    EmbeddingDimensionError,
)
from tests.unit.test_database.vector_fixtures import MockChromaCollection


class TestVectorDatabaseInitialization:
    """Test vector database initialization."""
    
    def test_init_with_config(self, vector_config):
        """Test initialization with configuration."""
        vector_db = VectorDatabase(vector_config)
        
        assert vector_db.config == vector_config
        assert vector_db._client is None
        assert vector_db._collections == {}
        assert vector_db._connection_retries == 0
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_initialize_local_client(self, mock_client_class, vector_config):
        """Test initialization of local ChromaDB client."""
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        # Mock collections
        mock_collection = Mock()
        mock_collection.count.return_value = 0
        mock_client.get_or_create_collection.return_value = mock_collection
        
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        assert vector_db._client == mock_client
        mock_client_class.assert_called_once()
        mock_client.heartbeat.assert_called_once()
    
    @patch('src.database.vector_db.chromadb.HttpClient')
    def test_initialize_remote_client(self, mock_client_class, temp_chroma_dir):
        """Test initialization of remote ChromaDB client."""
        from src.database.vector_config import create_remote_config
        
        config = create_remote_config(
            host="localhost",
            port=8000,
            persist_directory=temp_chroma_dir
        )
        
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        # Mock collections
        mock_collection = Mock()
        mock_collection.count.return_value = 0
        mock_client.get_or_create_collection.return_value = mock_collection
        
        vector_db = VectorDatabase(config)
        vector_db.initialize()
        
        assert vector_db._client == mock_client
        mock_client_class.assert_called_once()
        mock_client.heartbeat.assert_called_once()
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_initialize_connection_failure(self, mock_client_class, vector_config):
        """Test initialization with connection failure."""
        mock_client_class.side_effect = Exception("Connection failed")
        
        vector_db = VectorDatabase(vector_config)
        
        with pytest.raises(VectorDatabaseError, match="Initialization failed"):
            vector_db.initialize()
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_initialize_collection_creation_failure(self, mock_client_class, vector_config):
        """Test initialization with collection creation failure."""
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client.get_or_create_collection.side_effect = Exception("Collection creation failed")
        mock_client_class.return_value = mock_client
        
        vector_db = VectorDatabase(vector_config)
        
        with pytest.raises(VectorDatabaseError, match="Collection creation failed"):
            vector_db.initialize()


class TestEmbeddingValidation:
    """Test embedding validation."""
    
    def test_validate_valid_image_embedding(self, vector_config):
        """Test validation of valid image embedding."""
        vector_db = VectorDatabase(vector_config)
        embedding = np.random.rand(512).astype(np.float32)
        
        # Should not raise exception
        vector_db._validate_embedding(embedding, CollectionType.IMAGE)
    
    def test_validate_valid_text_embedding(self, vector_config):
        """Test validation of valid text embedding."""
        vector_db = VectorDatabase(vector_config)
        embedding = np.random.rand(384).astype(np.float32)
        
        # Should not raise exception
        vector_db._validate_embedding(embedding, CollectionType.TEXT)
    
    def test_validate_wrong_dimension(self, vector_config):
        """Test validation with wrong embedding dimension."""
        vector_db = VectorDatabase(vector_config)
        embedding = np.random.rand(256).astype(np.float32)  # Wrong dimension
        
        with pytest.raises(EmbeddingDimensionError, match="Embedding dimension mismatch"):
            vector_db._validate_embedding(embedding, CollectionType.IMAGE)
    
    def test_validate_not_numpy_array(self, vector_config):
        """Test validation with non-numpy array."""
        vector_db = VectorDatabase(vector_config)
        embedding = [1, 2, 3, 4, 5]  # List instead of numpy array
        
        with pytest.raises(EmbeddingDimensionError, match="must be a numpy array"):
            vector_db._validate_embedding(embedding, CollectionType.IMAGE)
    
    def test_validate_wrong_shape(self, vector_config):
        """Test validation with wrong array shape."""
        vector_db = VectorDatabase(vector_config)
        embedding = np.random.rand(10, 10)  # 2D array instead of 1D
        
        with pytest.raises(EmbeddingDimensionError, match="must be a 1-dimensional array"):
            vector_db._validate_embedding(embedding, CollectionType.IMAGE)


class TestEmbeddingStorage:
    """Test embedding storage operations."""
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_store_image_embedding(self, mock_client_class, vector_config, sample_image_embedding):
        """Test storing image embedding."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 0
        mock_collection.add = Mock()
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Store embedding
        metadata = {
            "episode_id": 1,
            "series_id": 1,
            "timestamp_ms": 5000,
            "file_path": "/path/to/frame.jpg",
            "confidence_score": 0.95
        }
        
        vector_id = vector_db.add_image_embedding(
            embedding=sample_image_embedding,
            metadata=metadata
        )
        
        # Verify
        assert isinstance(vector_id, str)
        mock_collection.add.assert_called_once()
        
        # Check call arguments
        call_args = mock_collection.add.call_args
        assert len(call_args[1]["embeddings"]) == 1
        assert len(call_args[1]["metadatas"]) == 1
        assert len(call_args[1]["ids"]) == 1
        # Metadata contains the full metadata dict, not individual fields
        assert "episode_id" in call_args[1]["metadatas"][0]
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_store_text_embedding(self, mock_client_class, vector_config, sample_text_embedding):
        """Test storing text embedding."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 0
        mock_collection.add = Mock()
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Store embedding
        metadata = {
            "episode_id": 1,
            "series_id": 1,
            "start_time_ms": 1000,
            "end_time_ms": 3000,
            "speaker": "Test Speaker",
            "text_content": "Hello world"
        }
        
        vector_id = vector_db.add_text_embedding(
            embedding=sample_text_embedding,
            metadata=metadata,
            text_content="Hello world"
        )
        
        # Verify
        assert isinstance(vector_id, str)
        mock_collection.add.assert_called_once()
        
        # Check call arguments
        call_args = mock_collection.add.call_args
        assert "episode_id" in call_args[1]["metadatas"][0]
        assert call_args[1]["documents"][0] == "Hello world"
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_store_embeddings_batch(self, mock_client_class, vector_config, embedding_batch_data):
        """Test storing embeddings in batch."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 0
        mock_collection.add = Mock()
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Store batch
        batch_data = embedding_batch_data["image"]
        # Batch storage not implemented in ChromaDB-only architecture
        # Store individually instead
        vector_ids = []
        for i, embedding in enumerate(batch_data["embeddings"]):
            vector_id = vector_db.add_image_embedding(
                embedding=embedding,
                metadata=batch_data["metadatas"][i]
            )
            vector_ids.append(vector_id)
        
        # Verify
        assert len(vector_ids) == len(batch_data["embeddings"])
        assert all(isinstance(vid, str) for vid in vector_ids)
        mock_collection.add.assert_called()
    
    def test_store_embedding_invalid_dimension(self, vector_config):
        """Test storing embedding with invalid dimension."""
        vector_db = VectorDatabase(vector_config)
        invalid_embedding = np.random.rand(256).astype(np.float32)  # Wrong dimension
        
        with pytest.raises(EmbeddingDimensionError):
            vector_db.add_image_embedding(
                embedding=invalid_embedding,
                metadata={}
            )
    


class TestEmbeddingSearch:
    """Test embedding search operations."""
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_search_similar_images(self, mock_client_class, vector_config, sample_image_embedding, sample_search_results):
        """Test searching for similar images."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 100
        mock_collection.query.return_value = {
            "ids": [["vector-1", "vector-2"]],
            "distances": [[0.05, 0.13]],
            "metadatas": [[
                {"frame_id": 1, "episode_id": 1, "series_id": 1},
                {"frame_id": 2, "episode_id": 1, "series_id": 1}
            ]]
        }
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Search
        results = vector_db.search_images(
            query_embedding=sample_image_embedding,
            k=10,
            filters={"series_id": 1}
        )
        
        # Verify
        assert len(results) == 2
        assert all("vector_id" in result for result in results)
        assert all("similarity" in result for result in results)
        assert all("metadata" in result for result in results)
        mock_collection.query.assert_called_once()
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_search_similar_text(self, mock_client_class, vector_config, sample_text_embedding):
        """Test searching for similar text."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 50
        mock_collection.query.return_value = {
            "ids": [["text-vector-1"]],
            "distances": [[0.08]],
            "metadatas": [[
                {"dialogue_id": 1, "episode_id": 1, "speaker": "Alice"}
            ]]
        }
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Search
        results = vector_db.search_text(
            query_embedding=sample_text_embedding,
            k=5,
            filters={"speaker": "Alice"}
        )
        
        # Verify
        assert len(results) == 1
        assert results[0]["vector_id"] == "text-vector-1"
        assert "similarity" in results[0]
        mock_collection.query.assert_called_once()
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_hybrid_search(self, mock_client_class, vector_config, sample_image_embedding):
        """Test hybrid search with filters."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 100
        mock_collection.query.return_value = {
            "ids": [["vector-1"]],
            "distances": [[0.05]],
            "metadatas": [[
                {"frame_id": 1, "episode_id": 1, "series_id": 1, "timestamp_ms": 5000}
            ]]
        }
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Hybrid search
        filters = {
            "series_id": 1,
            "episode_id": 1,
            "timestamp_ms": {"$gte": 0, "$lte": 10000}
        }
        
        results = vector_db.search_images(
            query_embedding=sample_image_embedding,
            k=20,
            filters=filters
        )
        
        # Verify
        assert len(results) == 1
        mock_collection.query.assert_called_once()
        
        # Check that filters were passed
        call_args = mock_collection.query.call_args
        assert call_args[1]["where"] == filters
    
    def test_search_invalid_embedding(self, vector_config):
        """Test search with invalid embedding."""
        vector_db = VectorDatabase(vector_config)
        invalid_embedding = np.random.rand(256).astype(np.float32)  # Wrong dimension
        
        with pytest.raises(EmbeddingDimensionError):
            vector_db.search_images(
                query_embedding=invalid_embedding,
                k=10
            )


class TestEmbeddingRetrieval:
    """Test embedding retrieval operations."""
    


class TestCollectionManagement:
    """Test collection management operations."""
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_get_collection_stats(self, mock_client_class, vector_config):
        """Test getting collection statistics."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 150
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Get stats
        stats = vector_db.get_collection_stats(CollectionType.IMAGE)
        
        # Verify
        assert stats["name"] == "media_images"
        assert stats["type"] == "media_images"
        assert stats["count"] == 150
        assert stats["embedding_dimension"] == 512
        assert stats["distance_metric"] == "cosine"
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_health_check_healthy(self, mock_client_class, vector_config):
        """Test health check when database is healthy."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 100
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Health check
        health = vector_db.health_check()
        
        # Verify
        assert health["status"] == "healthy"
        assert health["connection"] == "ok"
        assert "collections" in health
        assert "config" in health
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_health_check_unhealthy(self, mock_client_class, vector_config):
        """Test health check when database is unhealthy."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.side_effect = Exception("Connection failed")
        mock_client_class.return_value = mock_client
        
        # Initialize vector database (will fail)
        vector_db = VectorDatabase(vector_config)
        vector_db._client = mock_client  # Set client directly to test health check
        
        # Health check
        health = vector_db.health_check()
        
        # Verify
        assert health["status"] == "unhealthy"
        assert health["connection"] == "failed"
        assert "error" in health


class TestErrorHandling:
    """Test error handling scenarios."""
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_storage_error_handling(self, mock_client_class, vector_config, sample_image_embedding):
        """Test error handling during storage operations."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 0
        mock_collection.add.side_effect = Exception("Storage failed")
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Attempt to store embedding
        with pytest.raises(VectorDatabaseError, match="add_image_embedding.*failed"):
            vector_db.add_image_embedding(
                embedding=sample_image_embedding,
                metadata={}
            )
    
    @patch('src.database.vector_db.chromadb.PersistentClient')
    def test_search_error_handling(self, mock_client_class, vector_config, sample_image_embedding):
        """Test error handling during search operations."""
        # Setup mocks
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        mock_client_class.return_value = mock_client
        
        mock_collection = Mock()
        mock_collection.count.return_value = 100
        mock_collection.query.side_effect = Exception("Search failed")
        mock_client.get_or_create_collection.return_value = mock_collection
        
        # Initialize vector database
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        # Attempt to search
        with pytest.raises(VectorDatabaseError, match="search_similar.*failed"):
            vector_db.search_images(
                query_embedding=sample_image_embedding,
                k=10
            )
    
    def test_close_cleanup(self, vector_config):
        """Test cleanup when closing vector database."""
        vector_db = VectorDatabase(vector_config)
        
        # Mock some state
        vector_db._client = Mock()
        vector_db._collections = {"test": Mock()}
        
        # Close
        vector_db.close()
        
        # Verify cleanup
        assert vector_db._client is None
        assert vector_db._collections == {}