"""Text encoder wrapper for semantic text embeddings.

This module provides a wrapper around Sentence Transformers for generating
embeddings from text, with support for batch processing, caching, and
performance optimization.
"""

import hashlib
import re
import time
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.models.config import TextEncoderConfig, TextModelVariant
from src.utils.logging import get_logger

logger = get_logger(__name__)


class TextEncodingError(Exception):
    """Exception raised when text encoding fails."""
    pass


class TextPreprocessor:
    """Text preprocessing utilities for cleaning and normalizing text."""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text for encoding.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    @staticmethod
    def split_long_text(text: str, max_length: int = 512, overlap: int = 50) -> List[str]:
        """Split long text into chunks with overlap.
        
        Args:
            text: Text to split
            max_length: Maximum length per chunk
            overlap: Number of characters to overlap between chunks
            
        Returns:
            List of text chunks
        """
        logger = get_logger(__name__)
        logger.debug(f"split_long_text - Starting: text_len={len(text)}, max_length={max_length}, overlap={overlap}")
        
        if len(text) <= max_length:
            logger.debug("split_long_text - Text fits in single chunk")
            return [text]
        
        chunks = []
        start = 0
        iteration_count = 0
        max_iterations = (len(text) // max(1, max_length - overlap)) * 2 + 10  # Safety limit
        
        logger.debug(f"split_long_text - Starting loop with max_iterations={max_iterations}")
        
        while start < len(text):
            iteration_count += 1
            
            if iteration_count > max_iterations:
                logger.error(f"split_long_text - Infinite loop detected! Breaking at iteration {iteration_count}")
                logger.error(f"split_long_text - Current state: start={start}, text_len={len(text)}, chunks_so_far={len(chunks)}")
                break
                
            if iteration_count % 50 == 0:
                logger.debug(f"split_long_text - Iteration {iteration_count}: start={start}, chunks_so_far={len(chunks)}")
            
            old_start = start
            end = start + max_length
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + max_length // 2:
                    end = sentence_end + 1
                else:
                    # Look for word boundary
                    word_end = text.rfind(' ', start, end)
                    if word_end > start + max_length // 2:
                        end = word_end
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
                logger.debug(f"split_long_text - Added chunk {len(chunks)}: len={len(chunk)}, start={start}, end={end}")
            
            # Calculate next start position with proper bounds checking
            next_start = end - overlap
            
            # Ensure we make progress: next start must be greater than current start
            # and cannot be negative
            if next_start <= start:
                next_start = start + max(1, (max_length - overlap) // 2)
            
            # Ensure next_start is not negative
            if next_start < 0:
                next_start = end
            
            start = next_start
            
            # Safety checks to prevent infinite loop
            if start <= old_start and end >= len(text):
                logger.debug("split_long_text - Safety break: no progress made and reached end")
                break
                
            if start >= len(text):
                logger.debug("split_long_text - Reached end of text")
                break
                
            logger.debug(f"split_long_text - Next iteration: start={start} (was {old_start})")
        
        logger.info(f"split_long_text - Completed: {len(chunks)} chunks in {iteration_count} iterations")
        return chunks


class TextEncoder:
    """Text encoder wrapper for semantic text embeddings.
    
    This class provides a high-level interface to Sentence Transformers
    with support for batch processing, text preprocessing, and caching.
    
    Example:
        >>> config = TextEncoderConfig(model_name=TextModelVariant.ALL_MINILM_L6_V2)
        >>> encoder = TextEncoder(config)
        >>> 
        >>> # Encode single text
        >>> embedding = encoder.encode_text("Hello world")
        >>> 
        >>> # Encode batch of texts
        >>> embeddings = encoder.encode_batch(["Hello", "World", "AI"])
        >>> 
        >>> # Calculate similarity
        >>> similarity = encoder.calculate_similarity(embeddings[0], embeddings[1])
    """
    
    def __init__(self, config: Optional[TextEncoderConfig] = None):
        """Initialize text encoder with configuration.
        
        Args:
            config: Text encoder configuration settings
        """
        self.config = config or TextEncoderConfig()
        self.device = self.config.actual_device
        self.model = None
        self.preprocessor = TextPreprocessor()
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._performance_stats = {
            "texts_processed": 0,
            "total_inference_time": 0.0,
            "cache_hits": 0,
            "preprocessing_time": 0.0,
        }
        
        logger.info(f"Initializing text encoder with model {self.config.variant} on {self.device}")
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the sentence transformer model."""
        logger.info(f"_load_model - Starting model loading: {self.config.variant.value}")
        try:
            start_time = time.time()
            
            logger.debug(f"_load_model - Creating SentenceTransformer with device={self.device}")
            # Load model
            self.model = SentenceTransformer(
                self.config.variant.value,
                device=self.device,
                cache_folder=str(self.config.manager.cache_dir) if hasattr(self.config, 'manager') else None
            )
            
            model_loaded_time = time.time() - start_time
            logger.info(f"_load_model - SentenceTransformer created in {model_loaded_time:.2f}s")
            
            # Configure model settings
            logger.debug("_load_model - Configuring model settings")
            if hasattr(self.model, 'max_seq_length'):
                old_length = getattr(self.model, 'max_seq_length', 'unknown')
                self.model.max_seq_length = self.config.max_sequence_length
                logger.debug(f"_load_model - Updated max_seq_length from {old_length} to {self.config.max_sequence_length}")
            
            load_time = time.time() - start_time
            logger.info(f"_load_model - Text encoder model loaded successfully in {load_time:.2f}s")
            
        except Exception as e:
            load_time = time.time() - start_time if 'start_time' in locals() else 0
            logger.error(f"_load_model - Failed to load text encoder model after {load_time:.2f}s: {e}")
            raise TextEncodingError(f"Model loading failed: {e}")
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text.
        
        Args:
            text: Input text
            
        Returns:
            MD5 hash of text
        """
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _check_cache(self, cache_key: str) -> Optional[np.ndarray]:
        """Check if embedding exists in cache.
        
        Args:
            cache_key: Cache key to check
            
        Returns:
            Cached embedding or None
        """
        if not self.config.cache_embeddings:
            return None
        
        if cache_key in self._embedding_cache:
            self._performance_stats["cache_hits"] += 1
            logger.debug(f"Cache hit for key: {cache_key[:8]}...")
            return self._embedding_cache[cache_key]
        
        return None
    
    def _store_cache(self, cache_key: str, embedding: np.ndarray) -> None:
        """Store embedding in cache.
        
        Args:
            cache_key: Cache key
            embedding: Embedding to cache
        """
        if not self.config.cache_embeddings:
            return
        
        # Check cache size limit
        if len(self._embedding_cache) >= self.config.max_cache_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(self._embedding_cache))
            del self._embedding_cache[oldest_key]
            logger.debug("Cache full, removed oldest entry")
        
        self._embedding_cache[cache_key] = embedding
        logger.debug(f"Cached embedding for key: {cache_key[:8]}...")
    
    def encode_text(self, text: str, preprocess: bool = True) -> np.ndarray:
        """Encode a single text to embedding.
        
        Args:
            text: Text string to encode
            preprocess: Whether to preprocess the text
            
        Returns:
            Normalized text embedding as numpy array
            
        Raises:
            TextEncodingError: If encoding fails
            
        Example:
            >>> encoder = TextEncoder()
            >>> embedding = encoder.encode_text("Hello world")
            >>> print(f"Embedding shape: {embedding.shape}")
        """
        if not text or not text.strip():
            raise TextEncodingError("Text input cannot be empty")
        
        try:
            # Preprocess text if requested
            if preprocess:
                start_time = time.time()
                processed_text = self.preprocessor.clean_text(text)
                self._performance_stats["preprocessing_time"] += time.time() - start_time
            else:
                processed_text = text
            
            # Check cache
            cache_key = self._get_cache_key(processed_text)
            cached_embedding = self._check_cache(cache_key)
            if cached_embedding is not None:
                return cached_embedding
            
            # Handle long text by splitting
            if len(processed_text) > self.config.max_sequence_length:
                chunks = self.preprocessor.split_long_text(
                    processed_text, 
                    self.config.max_sequence_length
                )
                
                # Encode chunks and average
                chunk_embeddings = []
                for chunk in chunks:
                    chunk_embedding = self._encode_single_text(chunk)
                    chunk_embeddings.append(chunk_embedding)
                
                # Average embeddings
                embedding = np.mean(chunk_embeddings, axis=0)
                
                # Normalize if configured
                if self.config.normalize_embeddings:
                    embedding = embedding / np.linalg.norm(embedding)
            else:
                embedding = self._encode_single_text(processed_text)
            
            # Store in cache
            self._store_cache(cache_key, embedding)
            
            self._performance_stats["texts_processed"] += 1
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to encode text: {e}")
            raise TextEncodingError(f"Text encoding failed: {e}")
    
    def _encode_single_text(self, text: str) -> np.ndarray:
        """Encode a single text without preprocessing or caching.
        
        Args:
            text: Text to encode
            
        Returns:
            Text embedding
        """
        start_time = time.time()
        
        # Generate embedding
        with torch.no_grad():
            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=self.config.normalize_embeddings,
                show_progress_bar=False
            )
        
        inference_time = time.time() - start_time
        self._performance_stats["total_inference_time"] += inference_time
        
        logger.debug(f"Encoded text in {inference_time:.3f}s, shape: {embedding.shape}")
        return embedding
    
    def encode_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        preprocess: bool = True,
        show_progress: bool = False
    ) -> List[np.ndarray]:
        """Encode multiple texts in batches.
        
        Args:
            texts: List of text strings to encode
            batch_size: Batch size for processing (uses config default if None)
            preprocess: Whether to preprocess the texts
            show_progress: Whether to show progress bar
            
        Returns:
            List of normalized text embeddings
            
        Raises:
            TextEncodingError: If batch encoding fails
            
        Example:
            >>> encoder = TextEncoder()
            >>> embeddings = encoder.encode_batch(["Hello", "World", "AI"])
            >>> print(f"Encoded {len(embeddings)} texts")
        """
        if not texts:
            return []
        
        batch_size = batch_size or self.config.batch_size
        embeddings = []
        
        logger.info(f"Encoding {len(texts)} texts in batches of {batch_size}")
        
        try:
            # Preprocess texts if requested
            if preprocess:
                start_time = time.time()
                processed_texts = [self.preprocessor.clean_text(text) for text in texts]
                self._performance_stats["preprocessing_time"] += time.time() - start_time
            else:
                processed_texts = texts
            
            # Process in batches
            for i in range(0, len(processed_texts), batch_size):
                batch = processed_texts[i:i + batch_size]
                
                # Check cache for each text in batch
                batch_embeddings = []
                texts_to_encode = []
                cache_keys = []
                
                for text in batch:
                    cache_key = self._get_cache_key(text)
                    cached_embedding = self._check_cache(cache_key)
                    
                    if cached_embedding is not None:
                        batch_embeddings.append(cached_embedding)
                        cache_keys.append(None)  # Placeholder
                    else:
                        batch_embeddings.append(None)  # Placeholder
                        texts_to_encode.append(text)
                        cache_keys.append(cache_key)
                
                # Encode uncached texts
                if texts_to_encode:
                    start_time = time.time()
                    
                    with torch.no_grad():
                        new_embeddings = self.model.encode(
                            texts_to_encode,
                            batch_size=len(texts_to_encode),
                            convert_to_numpy=True,
                            normalize_embeddings=self.config.normalize_embeddings,
                            show_progress_bar=show_progress and i == 0
                        )
                    
                    inference_time = time.time() - start_time
                    self._performance_stats["total_inference_time"] += inference_time
                    self._performance_stats["texts_processed"] += len(texts_to_encode)
                    
                    # Fill in the new embeddings and cache them
                    new_idx = 0
                    for j, embedding in enumerate(batch_embeddings):
                        if embedding is None:
                            new_embedding = new_embeddings[new_idx]
                            batch_embeddings[j] = new_embedding
                            
                            # Cache the embedding
                            if cache_keys[j] is not None:
                                self._store_cache(cache_keys[j], new_embedding)
                            
                            new_idx += 1
                
                embeddings.extend(batch_embeddings)
                
                if len(embeddings) % 100 == 0:
                    logger.info(f"Processed {len(embeddings)}/{len(texts)} texts")
            
            logger.info(f"Successfully encoded {len(embeddings)} texts")
            return embeddings
            
        except Exception as e:
            logger.error(f"Batch text encoding failed: {e}")
            raise TextEncodingError(f"Batch encoding failed: {e}")
    
    def calculate_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
        method: str = "cosine"
    ) -> float:
        """Calculate similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            method: Similarity method ("cosine" or "dot")
            
        Returns:
            Similarity score (0-1 for cosine, unbounded for dot product)
            
        Raises:
            TextEncodingError: If similarity calculation fails
            
        Example:
            >>> encoder = TextEncoder()
            >>> emb1 = encoder.encode_text("cat")
            >>> emb2 = encoder.encode_text("kitten")
            >>> similarity = encoder.calculate_similarity(emb1, emb2)
            >>> print(f"Similarity: {similarity:.3f}")
        """
        try:
            if embedding1.shape != embedding2.shape:
                raise TextEncodingError(
                    f"Embedding shapes don't match: {embedding1.shape} vs {embedding2.shape}"
                )
            
            if method == "cosine":
                # Cosine similarity
                dot_product = np.dot(embedding1, embedding2)
                norm1 = np.linalg.norm(embedding1)
                norm2 = np.linalg.norm(embedding2)
                
                if norm1 == 0 or norm2 == 0:
                    return 0.0
                
                similarity = dot_product / (norm1 * norm2)
                # Clamp to [0, 1] range
                return float(max(0.0, min(1.0, (similarity + 1) / 2)))
                
            elif method == "dot":
                # Dot product similarity
                return float(np.dot(embedding1, embedding2))
            else:
                raise TextEncodingError(f"Unsupported similarity method: {method}")
                
        except Exception as e:
            logger.error(f"Similarity calculation failed: {e}")
            raise TextEncodingError(f"Similarity calculation failed: {e}")
    
    def find_most_similar(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: List[np.ndarray],
        top_k: int = 5
    ) -> List[tuple]:
        """Find most similar embeddings to a query.
        
        Args:
            query_embedding: Query embedding
            candidate_embeddings: List of candidate embeddings
            top_k: Number of top results to return
            
        Returns:
            List of (index, similarity_score) tuples, sorted by similarity
            
        Example:
            >>> encoder = TextEncoder()
            >>> query = encoder.encode_text("artificial intelligence")
            >>> candidates = [encoder.encode_text(text) for text in texts]
            >>> results = encoder.find_most_similar(query, candidates, top_k=3)
            >>> for idx, score in results:
            ...     print(f"Text {idx}: {score:.3f}")
        """
        if not candidate_embeddings:
            return []
        
        similarities = []
        for i, candidate in enumerate(candidate_embeddings):
            similarity = self.calculate_similarity(query_embedding, candidate)
            similarities.append((i, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def semantic_search(
        self,
        query: str,
        corpus: List[str],
        top_k: int = 5,
        preprocess: bool = True
    ) -> List[Dict[str, Union[int, float, str]]]:
        """Perform semantic search on a corpus of texts.
        
        Args:
            query: Search query
            corpus: List of texts to search
            top_k: Number of top results to return
            preprocess: Whether to preprocess texts
            
        Returns:
            List of search results with text, index, and score
            
        Example:
            >>> encoder = TextEncoder()
            >>> corpus = ["I love cats", "Dogs are great", "Birds can fly"]
            >>> results = encoder.semantic_search("feline pets", corpus, top_k=2)
            >>> for result in results:
            ...     print(f"{result['text']}: {result['score']:.3f}")
        """
        if not corpus:
            return []
        
        try:
            # Encode query
            query_embedding = self.encode_text(query, preprocess=preprocess)
            
            # Encode corpus
            corpus_embeddings = self.encode_batch(corpus, preprocess=preprocess)
            
            # Find most similar
            similar_indices = self.find_most_similar(
                query_embedding, corpus_embeddings, top_k
            )
            
            # Format results
            results = []
            for idx, score in similar_indices:
                results.append({
                    "index": idx,
                    "text": corpus[idx],
                    "score": score
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            raise TextEncodingError(f"Semantic search failed: {e}")
    
    def get_performance_stats(self) -> Dict[str, Union[int, float]]:
        """Get performance statistics.
        
        Returns:
            Dictionary with performance metrics
            
        Example:
            >>> encoder = TextEncoder()
            >>> # ... process some texts ...
            >>> stats = encoder.get_performance_stats()
            >>> print(f"Processed {stats['texts_processed']} texts")
        """
        stats = self._performance_stats.copy()
        
        # Calculate derived metrics
        if stats["texts_processed"] > 0:
            stats["avg_inference_time"] = stats["total_inference_time"] / stats["texts_processed"]
            stats["avg_preprocessing_time"] = stats["preprocessing_time"] / stats["texts_processed"]
            stats["cache_hit_rate"] = stats["cache_hits"] / stats["texts_processed"]
        else:
            stats["avg_inference_time"] = 0.0
            stats["avg_preprocessing_time"] = 0.0
            stats["cache_hit_rate"] = 0.0
        
        return stats
    
    def clear_cache(self) -> None:
        """Clear the embedding cache.
        
        Example:
            >>> encoder = TextEncoder()
            >>> encoder.clear_cache()
            >>> print("Cache cleared")
        """
        self._embedding_cache.clear()
        logger.info("Embedding cache cleared")
    
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension for this model.
        
        Returns:
            Embedding dimension
            
        Example:
            >>> encoder = TextEncoder()
            >>> dim = encoder.get_embedding_dimension()
            >>> print(f"Embedding dimension: {dim}")
        """
        return self.config.embedding_dimension
    
    def __del__(self):
        """Cleanup resources when encoder is destroyed."""
        if hasattr(self, '_embedding_cache'):
            self._embedding_cache.clear()
        
        if hasattr(self, 'model') and self.model is not None:
            # Move model to CPU to free GPU memory
            if self.device == "cuda":
                try:
                    self.model = self.model.cpu()
                    torch.cuda.empty_cache()
                except Exception:
                    pass  # Ignore cleanup errors