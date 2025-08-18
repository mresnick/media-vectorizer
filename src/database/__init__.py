"""Database connections and schema management.

This package contains vector database utilities and configurations
for ChromaDB operations.
"""

from typing import List

# Import vector database components
from src.database.vector_db import (
    VectorDatabase,
    VectorDatabaseError,
    CollectionNotFoundError,
    EmbeddingDimensionError,
)

# Import vector database configuration
from src.database.vector_config import (
    VectorDatabaseConfig,
    VectorCollectionConfig,
    CollectionType,
    DistanceMetric,
    create_default_config,
)

__all__: List[str] = [
    # Vector database
    "VectorDatabase",
    "VectorDatabaseError",
    "CollectionNotFoundError",
    "EmbeddingDimensionError",
    # Vector database configuration
    "VectorDatabaseConfig",
    "VectorCollectionConfig",
    "CollectionType",
    "DistanceMetric",
    "create_default_config",
]