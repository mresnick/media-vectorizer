"""ChromaDB client wrapper for vector database operations - ChromaDB only."""

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import chromadb
import numpy as np
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.errors import ChromaError

from src.database.vector_config import (
    CollectionType,
    DistanceMetric,
    VectorDatabaseConfig,
    VectorCollectionConfig,
    create_default_config,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


class VectorDatabaseError(Exception):
    """Base exception for vector database operations."""
    pass


class CollectionNotFoundError(VectorDatabaseError):
    """Raised when a collection is not found."""
    pass


class EmbeddingDimensionError(VectorDatabaseError):
    """Raised when embedding dimensions don't match collection configuration."""
    pass


class VectorDatabase:
    """ChromaDB client wrapper for ChromaDB-only operations.
    
    This class provides a streamlined interface for ChromaDB operations
    without SQLite dependencies, storing all metadata directly in ChromaDB.
    
    Example:
        >>> vector_db = VectorDatabase()
        >>> vector_db.initialize()
        >>> vector_db.add_image_embedding(embedding, metadata)
    """
    
    def __init__(self, config: Optional[VectorDatabaseConfig] = None):
        """Initialize vector database client.
        
        Args:
            config: Vector database configuration (uses default if None)
        """
        self.config = config or create_default_config("./chroma")
        self._client: Optional[chromadb.Client] = None
        self._collections: Dict[str, Collection] = {}
        self._connection_retries = 0
        
        logger.info(f"VectorDatabase initialized with config: {self.config.connection.persist_directory}")
    
    def initialize(self) -> None:
        """Initialize ChromaDB client and collections.
        
        Raises:
            VectorDatabaseError: If initialization fails
        """
        try:
            self._create_client()
            self._create_collections()
            logger.info("Vector database initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize vector database: {e}")
            raise VectorDatabaseError(f"Initialization failed: {e}")
    
    def _create_client(self) -> None:
        """Create ChromaDB client based on configuration."""
        try:
            if self.config.connection.is_remote:
                # Remote ChromaDB connection
                settings = Settings(
                    chroma_server_host=self.config.connection.host,
                    chroma_server_http_port=self.config.connection.port,
                    chroma_server_ssl_enabled=self.config.connection.ssl_enabled,
                )
                
                if self.config.connection.auth_token:
                    settings.chroma_server_auth_credentials = self.config.connection.auth_token
                
                self._client = chromadb.HttpClient(settings=settings)
                logger.info(f"Connected to remote ChromaDB at {self.config.connection.host}:{self.config.connection.port}")
            else:
                # Local ChromaDB with complete series isolation
                # Ensure the series-specific directory exists
                series_persist_dir = Path(self.config.connection.persist_directory)
                series_persist_dir.mkdir(parents=True, exist_ok=True)
                
                settings = Settings(
                    persist_directory=str(series_persist_dir),
                    anonymized_telemetry=False,
                )
                
                if self.config.performance.memory_limit_mb:
                    settings.chroma_memory_limit_bytes = self.config.performance.memory_limit_mb * 1024 * 1024
                
                self._client = chromadb.PersistentClient(settings=settings)
                logger.info(f"Connected to local ChromaDB at {series_persist_dir}")
                
                # Verify that the database files are created in the correct location
                expected_db_file = series_persist_dir / "chroma.sqlite3"
                if expected_db_file.exists():
                    logger.info(f"✓ Database file confirmed at: {expected_db_file}")
                else:
                    logger.warning(f"⚠ Database file not yet created at: {expected_db_file}")
            
            # Test connection
            self._client.heartbeat()
            self._connection_retries = 0
            
        except Exception as e:
            self._connection_retries += 1
            logger.error(f"Failed to create ChromaDB client (attempt {self._connection_retries}): {e}")
            
            if self._connection_retries < self.config.connection.max_retries:
                time.sleep(self.config.batch.retry_delay_seconds)
                self._create_client()
            else:
                raise VectorDatabaseError(f"Failed to connect after {self._connection_retries} attempts: {e}")
    
    def _create_collections(self) -> None:
        """Create or get existing collections."""
        collections_to_create = [
            (CollectionType.IMAGE, self.config.image_collection),
            (CollectionType.TEXT, self.config.text_collection),
        ]
        
        for collection_type, collection_config in collections_to_create:
            try:
                collection = self._client.get_or_create_collection(
                    name=collection_config.name,
                    metadata={
                        "hnsw:space": collection_config.distance_metric.value,
                        "embedding_dimension": collection_config.embedding_dimension,
                        "collection_type": collection_type.value,
                    }
                )
                
                self._collections[collection_config.name] = collection
                logger.info(f"Collection '{collection_config.name}' ready with {collection.count()} embeddings")
                
            except Exception as e:
                logger.error(f"Failed to create collection '{collection_config.name}': {e}")
                raise VectorDatabaseError(f"Collection creation failed: {e}")
    
    @contextmanager
    def _handle_operation(self, operation_name: str):
        """Context manager for handling database operations with error handling.
        
        Args:
            operation_name: Name of the operation for logging
        """
        start_time = time.time()
        try:
            yield
            duration = time.time() - start_time
            logger.debug(f"{operation_name} completed in {duration:.3f}s")
        except ChromaError as e:
            logger.error(f"{operation_name} failed with ChromaDB error: {e}")
            raise VectorDatabaseError(f"{operation_name} failed: {e}")
        except Exception as e:
            logger.error(f"{operation_name} failed with unexpected error: {e}")
            raise VectorDatabaseError(f"{operation_name} failed: {e}")
    
    def _validate_embedding(self, embedding: np.ndarray, collection_type: CollectionType) -> None:
        """Validate embedding dimensions and format.
        
        Args:
            embedding: Embedding vector to validate
            collection_type: Type of collection
            
        Raises:
            EmbeddingDimensionError: If embedding dimensions are invalid
        """
        if not isinstance(embedding, np.ndarray):
            raise EmbeddingDimensionError("Embedding must be a numpy array")
        
        if embedding.ndim != 1:
            raise EmbeddingDimensionError("Embedding must be a 1-dimensional array")
        
        expected_dim = self.config.get_collection_config(collection_type).embedding_dimension
        if embedding.shape[0] != expected_dim:
            raise EmbeddingDimensionError(
                f"Embedding dimension mismatch for {collection_type.value}: "
                f"expected {expected_dim}, got {embedding.shape[0]}"
            )
    
    def _generate_vector_id(self) -> str:
        """Generate a unique vector ID.
        
        Returns:
            Unique vector ID string
        """
        return str(uuid.uuid4())
    
    def _validate_metadata_for_chromadb(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and clean metadata for ChromaDB compatibility.
        
        ChromaDB only accepts Bool, Int, Float, or Str values in metadata.
        This method filters out None values and converts unsupported types.
        
        Args:
            metadata: Original metadata dictionary
            
        Returns:
            Cleaned metadata dictionary compatible with ChromaDB
        """
        cleaned_metadata = {}
        
        for key, value in metadata.items():
            if value is None:
                continue
                
            # Convert supported types
            if isinstance(value, (bool, int, float, str)):
                cleaned_metadata[key] = value
            elif isinstance(value, (list, dict)):
                # Convert complex types to JSON strings
                cleaned_metadata[key] = json.dumps(value) if value else ""
            else:
                # Convert other types to strings
                cleaned_metadata[key] = str(value)
        
        return cleaned_metadata
    
    def _enrich_metadata_with_scene_context(
        self,
        metadata: Dict[str, Any],
        scene_info: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Enrich metadata with scene context information.
        
        Args:
            metadata: Base metadata dictionary
            scene_info: Scene information to add
            
        Returns:
            Enhanced metadata with scene context
        """
        enhanced_metadata = metadata.copy()
        
        if scene_info:
            # Only add fields that have non-None values
            scene_fields = {
                "scene_id": scene_info.get("scene_id"),
                "scene_start_ms": scene_info.get("start_timestamp_ms"),
                "scene_end_ms": scene_info.get("end_timestamp_ms"),
                "scene_duration_ms": scene_info.get("duration_ms"),
                "scene_type": scene_info.get("scene_type"),
                "scene_confidence": scene_info.get("confidence_score", 1.0),
                "is_scene_representative": scene_info.get("is_representative", False)
            }
            
            # Filter out None values before adding to metadata
            for key, value in scene_fields.items():
                if value is not None:
                    enhanced_metadata[key] = value
        
        return enhanced_metadata
    
    def add_image_embedding(
        self,
        embedding: np.ndarray,
        metadata: Dict[str, Any],
        vector_id: Optional[str] = None
    ) -> str:
        """Store image embedding in the vector database.
        
        Args:
            embedding: Image embedding vector
            metadata: Rich metadata for the embedding
            vector_id: Optional custom vector ID
            
        Returns:
            Vector ID of the stored embedding
            
        Raises:
            EmbeddingDimensionError: If embedding dimensions are invalid
            VectorDatabaseError: If storage operation fails
            
        Example:
            >>> embedding = np.random.rand(512)
            >>> metadata = {
            ...     "series_name": "Example Series",
            ...     "episode_title": "Episode 1",
            ...     "timestamp_ms": 5000,
            ...     "file_path": "/path/to/video.mp4"
            ... }
            >>> vector_id = vector_db.add_image_embedding(embedding, metadata)
        """
        self._validate_embedding(embedding, CollectionType.IMAGE)
        
        if vector_id is None:
            vector_id = self._generate_vector_id()
        
        # Validate and clean metadata for ChromaDB compatibility
        cleaned_metadata = self._validate_metadata_for_chromadb(metadata)
        
        collection = self._collections[self.config.image_collection.name]
        
        with self._handle_operation(f"add_image_embedding(vector_id={vector_id})"):
            collection.add(
                embeddings=[embedding.tolist()],
                metadatas=[cleaned_metadata],
                ids=[vector_id]
            )
        
        logger.debug(f"Stored image embedding with vector_id={vector_id}")
        return vector_id
    
    def add_text_embedding(
        self,
        embedding: np.ndarray,
        metadata: Dict[str, Any],
        text_content: str,
        vector_id: Optional[str] = None
    ) -> str:
        """Store text embedding in the vector database.
        
        Args:
            embedding: Text embedding vector
            metadata: Rich metadata for the embedding
            text_content: The original text content
            vector_id: Optional custom vector ID
            
        Returns:
            Vector ID of the stored embedding
            
        Raises:
            EmbeddingDimensionError: If embedding dimensions are invalid
            VectorDatabaseError: If storage operation fails
            
        Example:
            >>> embedding = np.random.rand(384)
            >>> metadata = {
            ...     "series_name": "Example Series",
            ...     "episode_title": "Episode 1",
            ...     "speaker": "John",
            ...     "start_time_ms": 5000
            ... }
            >>> vector_id = vector_db.add_text_embedding(embedding, metadata, "Hello world")
        """
        self._validate_embedding(embedding, CollectionType.TEXT)
        
        if vector_id is None:
            vector_id = self._generate_vector_id()
        
        # Validate and clean metadata for ChromaDB compatibility
        cleaned_metadata = self._validate_metadata_for_chromadb(metadata)
        logger.debug(f"Original metadata keys: {list(metadata.keys())}")
        logger.debug(f"Cleaned metadata keys: {list(cleaned_metadata.keys())}")
        
        collection = self._collections[self.config.text_collection.name]
        
        with self._handle_operation(f"add_text_embedding(vector_id={vector_id})"):
            collection.add(
                embeddings=[embedding.tolist()],
                metadatas=[cleaned_metadata],
                documents=[text_content],
                ids=[vector_id]
            )
        
        logger.debug(f"Stored text embedding with vector_id={vector_id}")
        return vector_id
    
    def search_images(
        self,
        query_embedding: np.ndarray,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar image embeddings.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            filters: Metadata filters to apply
            similarity_threshold: Minimum similarity threshold
            
        Returns:
            List of search results with metadata and scores
            
        Example:
            >>> query_embedding = np.random.rand(512)
            >>> results = vector_db.search_images(
            ...     query_embedding, k=10, filters={"series_name": "Example Series"}
            ... )
        """
        return self._search_similar(
            query_embedding=query_embedding,
            collection_type=CollectionType.IMAGE,
            k=k,
            filters=filters,
            similarity_threshold=similarity_threshold
        )
    
    def search_text(
        self,
        query_embedding: np.ndarray,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar text embeddings.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            filters: Metadata filters to apply
            similarity_threshold: Minimum similarity threshold
            
        Returns:
            List of search results with metadata and scores
            
        Example:
            >>> query_embedding = np.random.rand(384)
            >>> results = vector_db.search_text(
            ...     query_embedding, k=5, filters={"speaker": "John"}
            ... )
        """
        return self._search_similar(
            query_embedding=query_embedding,
            collection_type=CollectionType.TEXT,
            k=k,
            filters=filters,
            similarity_threshold=similarity_threshold
        )
    
    def _search_similar(
        self,
        query_embedding: np.ndarray,
        collection_type: CollectionType,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Internal method for similarity search.
        
        Args:
            query_embedding: Query embedding vector
            collection_type: Type of collection to search
            k: Number of results to return
            filters: Metadata filters to apply
            similarity_threshold: Minimum similarity threshold
            
        Returns:
            List of search results with metadata and scores
        """
        self._validate_embedding(query_embedding, collection_type)
        
        # Use default values if not provided
        k = k or self.config.search.default_k
        k = min(k, self.config.search.max_k)
        similarity_threshold = similarity_threshold or self.config.search.similarity_threshold
        
        # Get collection
        collection_config = self.config.get_collection_config(collection_type)
        collection = self._collections[collection_config.name]
        
        # Prepare where clause for filtering
        where_clause = None
        if filters and self.config.search.enable_metadata_filtering:
            where_clause = filters
        
        # Determine what to include based on collection type
        include = ["metadatas", "distances"]
        if collection_type == CollectionType.TEXT:
            include.append("documents")
        
        with self._handle_operation(f"search_similar({collection_type.value}, k={k})"):
            results = collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=k,
                where=where_clause,
                include=include
            )
        
        # Process results
        processed_results = []
        if results["ids"] and results["ids"][0]:
            for i, vector_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i]
                metadata = results["metadatas"][0][i]
                
                # Convert distance to similarity score (depends on metric)
                if collection_config.distance_metric == DistanceMetric.COSINE:
                    similarity = 1.0 - distance
                elif collection_config.distance_metric == DistanceMetric.L2:
                    similarity = 1.0 / (1.0 + distance)
                else:  # Inner product
                    similarity = distance
                
                # Apply similarity threshold
                if similarity >= similarity_threshold:
                    result = {
                        "vector_id": vector_id,
                        "similarity": similarity,
                        "distance": distance,
                        "metadata": metadata
                    }
                    
                    # Add document content for text results
                    if collection_type == CollectionType.TEXT and "documents" in results:
                        result["document"] = results["documents"][0][i]
                    
                    processed_results.append(result)
        
        logger.debug(f"Found {len(processed_results)} similar {collection_type.value} embeddings")
        return processed_results
    
    def search_images_with_scene_context(
        self,
        query_embedding: np.ndarray,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None,
        group_by_scene: bool = True
    ) -> List[Dict[str, Any]]:
        """Search for similar image embeddings with scene context grouping.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            filters: Metadata filters to apply
            similarity_threshold: Minimum similarity threshold
            group_by_scene: Whether to group results by scene
            
        Returns:
            List of search results with scene context
        """
        # Get regular search results
        results = self.search_images(
            query_embedding, k=k*2 if group_by_scene else k,
            filters=filters, similarity_threshold=similarity_threshold
        )
        
        if not group_by_scene:
            return results
        
        # Group results by scene
        scene_groups = {}
        for result in results:
            metadata = result['metadata']
            scene_id = metadata.get('scene_id')
            
            if scene_id:
                if scene_id not in scene_groups:
                    scene_groups[scene_id] = {
                        'scene_id': scene_id,
                        'scene_start_ms': metadata.get('scene_start_ms'),
                        'scene_end_ms': metadata.get('scene_end_ms'),
                        'scene_duration_ms': metadata.get('scene_duration_ms'),
                        'scene_type': metadata.get('scene_type'),
                        'series_name': metadata.get('series_name'),
                        'episode_title': metadata.get('episode_title'),
                        'results': [],
                        'best_similarity': 0.0
                    }
                
                scene_groups[scene_id]['results'].append(result)
                scene_groups[scene_id]['best_similarity'] = max(
                    scene_groups[scene_id]['best_similarity'],
                    result['similarity']
                )
        
        # Convert to list and sort by best similarity
        grouped_results = list(scene_groups.values())
        grouped_results.sort(key=lambda x: x['best_similarity'], reverse=True)
        
        # Limit to requested number of scenes
        return grouped_results[:k or self.config.search.default_k]
    
    def search_text_with_scene_context(
        self,
        query_embedding: np.ndarray,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None,
        group_by_scene: bool = True
    ) -> List[Dict[str, Any]]:
        """Search for similar text embeddings with scene context grouping.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            filters: Metadata filters to apply
            similarity_threshold: Minimum similarity threshold
            group_by_scene: Whether to group results by scene
            
        Returns:
            List of search results with scene context
        """
        # Get regular search results
        results = self.search_text(
            query_embedding, k=k*2 if group_by_scene else k,
            filters=filters, similarity_threshold=similarity_threshold
        )
        
        if not group_by_scene:
            return results
        
        # Group results by scene
        scene_groups = {}
        for result in results:
            metadata = result['metadata']
            scene_id = metadata.get('scene_id')
            
            if scene_id:
                if scene_id not in scene_groups:
                    scene_groups[scene_id] = {
                        'scene_id': scene_id,
                        'scene_start_ms': metadata.get('scene_start_ms'),
                        'scene_end_ms': metadata.get('scene_end_ms'),
                        'scene_duration_ms': metadata.get('scene_duration_ms'),
                        'scene_type': metadata.get('scene_type'),
                        'series_name': metadata.get('series_name'),
                        'episode_title': metadata.get('episode_title'),
                        'results': [],
                        'best_similarity': 0.0
                    }
                
                scene_groups[scene_id]['results'].append(result)
                scene_groups[scene_id]['best_similarity'] = max(
                    scene_groups[scene_id]['best_similarity'],
                    result['similarity']
                )
        
        # Convert to list and sort by best similarity
        grouped_results = list(scene_groups.values())
        grouped_results.sort(key=lambda x: x['best_similarity'], reverse=True)
        
        # Limit to requested number of scenes
        return grouped_results[:k or self.config.search.default_k]
    
    def get_collection_count(self, collection_name: str) -> int:
        """Get count of embeddings in a collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Number of embeddings in the collection
        """
        if collection_name in self._collections:
            return self._collections[collection_name].count()
        return 0
    
    def get_collection_stats(self, collection_type: CollectionType) -> Dict[str, Any]:
        """Get statistics for a collection.
        
        Args:
            collection_type: Type of collection
            
        Returns:
            Dictionary with collection statistics
        """
        collection_config = self.config.get_collection_config(collection_type)
        collection = self._collections[collection_config.name]
        
        with self._handle_operation(f"get_collection_stats({collection_type.value})"):
            count = collection.count()
        
        return {
            "name": collection_config.name,
            "type": collection_type.value,
            "count": count,
            "embedding_dimension": collection_config.embedding_dimension,
            "distance_metric": collection_config.distance_metric.value
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check on the vector database.
        
        Returns:
            Dictionary with health status information
        """
        try:
            # Test connection
            self._client.heartbeat()
            
            # Get collection stats
            stats = {}
            for collection_type in [CollectionType.IMAGE, CollectionType.TEXT]:
                try:
                    stats[collection_type.value] = self.get_collection_stats(collection_type)
                except Exception as e:
                    stats[collection_type.value] = {"error": str(e)}
            
            return {
                "status": "healthy",
                "connection": "ok",
                "collections": stats,
                "config": {
                    "is_remote": self.config.connection.is_remote,
                    "persist_directory": str(self.config.connection.persist_directory)
                }
            }
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "connection": "failed"
            }
    
    def close(self) -> None:
        """Close database connections and cleanup resources."""
        try:
            if self._client:
                # ChromaDB doesn't have explicit close method for persistent client
                self._client = None
            
            self._collections.clear()
            logger.info("Vector database connections closed")
            
        except Exception as e:
            logger.error(f"Error closing vector database: {e}")


logger.info("Vector database module loaded successfully")