"""Test fixtures for vector database testing.

This module provides fixtures for testing vector database components
including mock embeddings, configurations, and test data.

NOTE: SQLAlchemy model imports have been removed as they don't exist 
in the ChromaDB-only architecture.
"""

import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from src.database.vector_config import (
    CollectionType,
    VectorDatabaseConfig,
    create_default_config,
)


@pytest.fixture
def temp_chroma_dir():
    """Create temporary directory for ChromaDB testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def vector_config(temp_chroma_dir):
    """Create vector database configuration for testing."""
    return create_default_config(temp_chroma_dir)


@pytest.fixture
def mock_chroma_client():
    """Create mock ChromaDB client."""
    client = Mock()
    client.heartbeat.return_value = True
    
    # Mock collections
    image_collection = Mock()
    image_collection.count.return_value = 0
    image_collection.add = Mock()
    image_collection.query = Mock()
    image_collection.get = Mock()
    image_collection.delete = Mock()
    
    text_collection = Mock()
    text_collection.count.return_value = 0
    text_collection.add = Mock()
    text_collection.query = Mock()
    text_collection.get = Mock()
    text_collection.delete = Mock()
    
    def get_or_create_collection(name, metadata=None):
        if "image" in name.lower():
            return image_collection
        else:
            return text_collection
    
    client.get_or_create_collection = get_or_create_collection
    
    return client


@pytest.fixture
def sample_image_embedding():
    """Create sample image embedding (512-dimensional)."""
    np.random.seed(42)  # For reproducible tests
    return np.random.rand(512).astype(np.float32)


@pytest.fixture
def sample_text_embedding():
    """Create sample text embedding (384-dimensional)."""
    np.random.seed(42)  # For reproducible tests
    return np.random.rand(384).astype(np.float32)


@pytest.fixture
def sample_image_embeddings():
    """Create multiple sample image embeddings."""
    np.random.seed(42)
    return [np.random.rand(512).astype(np.float32) for _ in range(10)]


@pytest.fixture
def sample_text_embeddings():
    """Create multiple sample text embeddings."""
    np.random.seed(42)
    return [np.random.rand(384).astype(np.float32) for _ in range(10)]


@pytest.fixture
def sample_search_results():
    """Create sample search results for testing."""
    return [
        {
            "vector_id": "test-vector-1",
            "similarity": 0.95,
            "distance": 0.05,
            "metadata": {
                "frame_id": 1,
                "episode_id": 1,
                "series_id": 1,
                "timestamp_ms": 5000,
                "file_path": "/path/to/frame1.jpg",
                "confidence_score": 0.95
            }
        },
        {
            "vector_id": "test-vector-2",
            "similarity": 0.87,
            "distance": 0.13,
            "metadata": {
                "frame_id": 2,
                "episode_id": 1,
                "series_id": 1,
                "timestamp_ms": 10000,
                "file_path": "/path/to/frame2.jpg",
                "confidence_score": 0.92
            }
        }
    ]


@pytest.fixture
def sample_text_search_results():
    """Create sample text search results for testing."""
    return [
        {
            "vector_id": "text-vector-1",
            "similarity": 0.92,
            "distance": 0.08,
            "metadata": {
                "dialogue_id": 1,
                "episode_id": 1,
                "series_id": 1,
                "start_time_ms": 1000,
                "end_time_ms": 3000,
                "speaker": "Alice",
                "text_content": "Hello, how are you?"
            }
        },
        {
            "vector_id": "text-vector-2",
            "similarity": 0.85,
            "distance": 0.15,
            "metadata": {
                "dialogue_id": 2,
                "episode_id": 1,
                "series_id": 1,
                "start_time_ms": 3000,
                "end_time_ms": 5000,
                "speaker": "Bob",
                "text_content": "I'm doing well, thank you."
            }
        }
    ]


@pytest.fixture
def mock_vector_db():
    """Create mock vector database for testing."""
    vector_db = Mock()
    
    # Mock initialization
    vector_db.initialize = Mock()
    
    # Mock storage methods
    vector_db.store_image_embedding = Mock(return_value="test-vector-id")
    vector_db.store_text_embedding = Mock(return_value="test-vector-id")
    vector_db.store_embeddings_batch = Mock(return_value=["vector-1", "vector-2", "vector-3"])
    
    # Mock search methods
    vector_db.search_similar_images = Mock(return_value=[])
    vector_db.search_similar_text = Mock(return_value=[])
    vector_db.hybrid_search = Mock(return_value=[])
    
    # Mock utility methods
    vector_db.get_embedding_by_id = Mock(return_value=None)
    vector_db.delete_embedding = Mock(return_value=True)
    vector_db.get_collection_stats = Mock(return_value={
        "name": "test_collection",
        "type": "image",
        "count": 100,
        "embedding_dimension": 512,
        "distance_metric": "cosine"
    })
    vector_db.health_check = Mock(return_value={
        "status": "healthy",
        "connection": "ok"
    })
    vector_db.close = Mock()
    
    return vector_db


@pytest.fixture
def embedding_batch_data():
    """Create batch embedding test data."""
    np.random.seed(42)
    
    # Image embeddings batch
    image_embeddings = [np.random.rand(512).astype(np.float32) for _ in range(5)]
    image_frame_ids = [1, 2, 3, 4, 5]
    image_metadatas = [
        {
            "episode_id": 1,
            "series_id": 1,
            "timestamp_ms": i * 5000,
            "file_path": f"/path/to/frame_{i}.jpg",
            "confidence_score": 0.9 + i * 0.01
        }
        for i in range(1, 6)
    ]
    
    # Text embeddings batch
    text_embeddings = [np.random.rand(384).astype(np.float32) for _ in range(3)]
    text_dialogue_ids = [1, 2, 3]
    text_metadatas = [
        {
            "episode_id": 1,
            "series_id": 1,
            "start_time_ms": i * 2000,
            "end_time_ms": (i + 1) * 2000,
            "speaker": "Speaker",
            "text_content": f"Test dialogue {i}",
            "confidence_score": 0.9 + i * 0.01
        }
        for i in range(1, 4)
    ]
    
    return {
        "image": {
            "embeddings": image_embeddings,
            "record_ids": image_frame_ids,
            "metadatas": image_metadatas
        },
        "text": {
            "embeddings": text_embeddings,
            "record_ids": text_dialogue_ids,
            "metadatas": text_metadatas
        }
    }


@pytest.fixture
def search_filters():
    """Create sample search filters for testing."""
    return {
        "basic": {
            "series_id": 1
        },
        "episode": {
            "episode_id": 1
        },
        "time_range": {
            "timestamp_ms": {"$gte": 1000, "$lte": 10000}
        },
        "speaker": {
            "speaker": "Alice"
        },
        "complex": {
            "series_id": 1,
            "episode_id": 1,
            "timestamp_ms": {"$gte": 0, "$lte": 60000}
        }
    }


@pytest.fixture
def performance_test_data():
    """Create large dataset for performance testing."""
    np.random.seed(42)
    
    # Large batch of embeddings
    large_image_batch = [np.random.rand(512).astype(np.float32) for _ in range(1000)]
    large_text_batch = [np.random.rand(384).astype(np.float32) for _ in range(500)]
    
    # Corresponding metadata
    image_metadatas = [
        {
            "episode_id": i % 10 + 1,
            "series_id": i % 3 + 1,
            "timestamp_ms": i * 1000,
            "file_path": f"/path/to/frame_{i}.jpg",
            "confidence_score": 0.8 + (i % 20) * 0.01
        }
        for i in range(1000)
    ]
    
    text_metadatas = [
        {
            "episode_id": i % 10 + 1,
            "series_id": i % 3 + 1,
            "start_time_ms": i * 2000,
            "end_time_ms": (i + 1) * 2000,
            "speaker": f"Speaker_{i % 5}",
            "text_content": f"Test dialogue content {i}",
            "confidence_score": 0.8 + (i % 20) * 0.01
        }
        for i in range(500)
    ]
    
    return {
        "image_embeddings": large_image_batch,
        "text_embeddings": large_text_batch,
        "image_metadatas": image_metadatas,
        "text_metadatas": text_metadatas,
        "image_record_ids": list(range(1, 1001)),
        "text_record_ids": list(range(1, 501))
    }


@pytest.fixture
def error_scenarios():
    """Create error scenarios for testing."""
    return {
        "dimension_mismatch": {
            "image_embedding": np.random.rand(256).astype(np.float32),  # Wrong dimension
            "text_embedding": np.random.rand(768).astype(np.float32)   # Wrong dimension
        },
        "invalid_embedding": {
            "not_numpy": [1, 2, 3, 4, 5],  # Not a numpy array
            "wrong_shape": np.random.rand(10, 10),  # 2D array instead of 1D
            "empty": np.array([])  # Empty array
        },
        "missing_metadata": {
            "no_frame_id": {"episode_id": 1},
            "no_dialogue_id": {"episode_id": 1},
            "empty": {}
        }
    }


class MockChromaCollection:
    """Mock ChromaDB collection for testing."""
    
    def __init__(self, name: str, embedding_dimension: int):
        self.name = name
        self.embedding_dimension = embedding_dimension
        self._data = {}
        self._embeddings = {}
        self._metadatas = {}
        self._count = 0
    
    def add(self, embeddings: List[List[float]], metadatas: List[Dict], ids: List[str]):
        """Mock add method."""
        for embedding, metadata, vector_id in zip(embeddings, metadatas, ids):
            self._embeddings[vector_id] = embedding
            self._metadatas[vector_id] = metadata
            self._count += 1
    
    def query(self, query_embeddings: List[List[float]], n_results: int = 10, 
              where: Dict = None, include: List[str] = None):
        """Mock query method."""
        # Simple mock that returns some results
        ids = list(self._embeddings.keys())[:n_results]
        distances = [0.1 * i for i in range(len(ids))]
        metadatas = [self._metadatas.get(id_, {}) for id_ in ids]
        
        return {
            "ids": [ids],
            "distances": [distances],
            "metadatas": [metadatas]
        }
    
    def get(self, ids: List[str], include: List[str] = None):
        """Mock get method."""
        found_ids = [id_ for id_ in ids if id_ in self._embeddings]
        embeddings = [self._embeddings.get(id_) for id_ in found_ids]
        metadatas = [self._metadatas.get(id_) for id_ in found_ids]
        
        return {
            "ids": found_ids,
            "embeddings": embeddings,
            "metadatas": metadatas
        }
    
    def delete(self, ids: List[str]):
        """Mock delete method."""
        for id_ in ids:
            if id_ in self._embeddings:
                del self._embeddings[id_]
                del self._metadatas[id_]
                self._count -= 1
    
    def count(self):
        """Mock count method."""
        return self._count


@pytest.fixture
def mock_chroma_collection():
    """Create mock ChromaDB collection."""
    return MockChromaCollection("test_collection", 512)