"""CLIP encoder wrapper for image and text embeddings.

This module provides a wrapper around OpenAI's CLIP model for generating
embeddings from images and text, with support for batch processing,
device management, and performance optimization.
"""

import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import clip
import numpy as np
import torch
from PIL import Image
from torch import Tensor

from src.models.config import CLIPConfig, CLIPModelVariant
from src.utils.logging import get_logger

logger = get_logger(__name__)


class CLIPEncodingError(Exception):
    """Exception raised when CLIP encoding fails."""
    pass


class CLIPEncoder:
    """CLIP encoder wrapper for image and text embeddings.
    
    This class provides a high-level interface to OpenAI's CLIP model
    with support for batch processing, caching, and device management.
    
    Example:
        >>> config = CLIPConfig(model_name=CLIPModelVariant.VIT_B_32)
        >>> encoder = CLIPEncoder(config)
        >>> 
        >>> # Encode single image
        >>> embedding = encoder.encode_image("path/to/image.jpg")
        >>> 
        >>> # Encode batch of images
        >>> embeddings = encoder.encode_images_batch(["img1.jpg", "img2.jpg"])
        >>> 
        >>> # Encode text
        >>> text_embedding = encoder.encode_text("a photo of a cat")
        >>> 
        >>> # Calculate similarity
        >>> similarity = encoder.calculate_similarity(embedding, text_embedding)
    """
    
    def __init__(self, config: Optional[CLIPConfig] = None):
        """Initialize CLIP encoder with configuration.
        
        Args:
            config: CLIP configuration settings
        """
        self.config = config or CLIPConfig()
        self.device = self.config.actual_device
        self.model = None
        self.preprocess = None
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._performance_stats = {
            "images_processed": 0,
            "texts_processed": 0,
            "total_inference_time": 0.0,
            "cache_hits": 0,
        }
        
        logger.info(f"Initializing CLIP encoder with model {self.config.variant} on {self.device}")
        self._load_model()
    
    def _load_model(self) -> None:
        """Load the CLIP model and preprocessing pipeline."""
        try:
            start_time = time.time()
            
            # Load model and preprocessing
            self.model, self.preprocess = clip.load(
                self.config.variant.value,
                device=self.device,
                download_root=str(self.config.manager.cache_dir) if hasattr(self.config, 'manager') else None
            )
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Enable mixed precision if configured
            if hasattr(self.config, 'performance') and self.config.performance.enable_mixed_precision:
                if self.device == "cuda":
                    self.model = self.model.half()
                    logger.info("Enabled mixed precision (FP16) for CLIP model")
            
            load_time = time.time() - start_time
            logger.info(f"CLIP model loaded successfully in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to load CLIP model: {e}")
            raise CLIPEncodingError(f"Model loading failed: {e}")
    
    def _get_cache_key(self, input_data: Union[str, bytes]) -> str:
        """Generate cache key for input data.
        
        Args:
            input_data: Input data (file path or text)
            
        Returns:
            MD5 hash of input data
        """
        if isinstance(input_data, str):
            data = input_data.encode('utf-8')
        else:
            data = input_data
        return hashlib.md5(data).hexdigest()
    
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
    
    def encode_image(self, image_input: Union[str, Path, Image.Image]) -> np.ndarray:
        """Encode a single image to embedding.
        
        Args:
            image_input: Image file path or PIL Image object
            
        Returns:
            Normalized image embedding as numpy array
            
        Raises:
            CLIPEncodingError: If encoding fails
            
        Example:
            >>> encoder = CLIPEncoder()
            >>> embedding = encoder.encode_image("photo.jpg")
            >>> print(f"Embedding shape: {embedding.shape}")
        """
        try:
            # Handle different input types
            if isinstance(image_input, (str, Path)):
                image_path = Path(image_input)
                if not image_path.exists():
                    raise CLIPEncodingError(f"Image file not found: {image_path}")
                
                # Check cache
                cache_key = self._get_cache_key(str(image_path))
                cached_embedding = self._check_cache(cache_key)
                if cached_embedding is not None:
                    return cached_embedding
                
                # Load image
                image = Image.open(image_path).convert('RGB')
            elif isinstance(image_input, Image.Image):
                image = image_input.convert('RGB')
                # For PIL images, use image data for cache key
                import io
                img_bytes = io.BytesIO()
                image.save(img_bytes, format='PNG')
                cache_key = self._get_cache_key(img_bytes.getvalue())
                
                cached_embedding = self._check_cache(cache_key)
                if cached_embedding is not None:
                    return cached_embedding
            else:
                raise CLIPEncodingError(f"Unsupported image input type: {type(image_input)}")
            
            # Preprocess image
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            
            # Generate embedding
            start_time = time.time()
            with torch.no_grad():
                if hasattr(self.config, 'performance') and self.config.performance.enable_mixed_precision and self.device == "cuda":
                    with torch.cuda.amp.autocast():
                        image_features = self.model.encode_image(image_tensor)
                else:
                    image_features = self.model.encode_image(image_tensor)
                
                # Normalize if configured
                if self.config.normalize_embeddings:
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            inference_time = time.time() - start_time
            self._performance_stats["total_inference_time"] += inference_time
            self._performance_stats["images_processed"] += 1
            
            # Convert to numpy
            embedding = image_features.cpu().numpy().squeeze()
            
            # Store in cache
            if isinstance(image_input, (str, Path)) or isinstance(image_input, Image.Image):
                self._store_cache(cache_key, embedding)
            
            logger.debug(f"Encoded image in {inference_time:.3f}s, shape: {embedding.shape}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to encode image: {e}")
            raise CLIPEncodingError(f"Image encoding failed: {e}")
    
    def encode_images_batch(
        self,
        image_inputs: List[Union[str, Path, Image.Image]],
        batch_size: Optional[int] = None
    ) -> List[np.ndarray]:
        """Encode multiple images in batches.
        
        Args:
            image_inputs: List of image file paths or PIL Image objects
            batch_size: Batch size for processing (uses config default if None)
            
        Returns:
            List of normalized image embeddings
            
        Raises:
            CLIPEncodingError: If batch encoding fails
            
        Example:
            >>> encoder = CLIPEncoder()
            >>> embeddings = encoder.encode_images_batch(["img1.jpg", "img2.jpg"])
            >>> print(f"Encoded {len(embeddings)} images")
        """
        if not image_inputs:
            return []
        
        batch_size = batch_size or self.config.batch_size
        embeddings = []
        
        logger.info(f"Encoding {len(image_inputs)} images in batches of {batch_size}")
        
        try:
            for i in range(0, len(image_inputs), batch_size):
                batch = image_inputs[i:i + batch_size]
                batch_embeddings = []
                
                # Process each image in the batch
                for image_input in batch:
                    embedding = self.encode_image(image_input)
                    batch_embeddings.append(embedding)
                
                embeddings.extend(batch_embeddings)
                
                if len(embeddings) % 100 == 0:
                    logger.info(f"Processed {len(embeddings)}/{len(image_inputs)} images")
            
            logger.info(f"Successfully encoded {len(embeddings)} images")
            return embeddings
            
        except Exception as e:
            logger.error(f"Batch image encoding failed: {e}")
            raise CLIPEncodingError(f"Batch encoding failed: {e}")
    
    def encode_text(self, text: str) -> np.ndarray:
        """Encode text to embedding.
        
        Args:
            text: Text string to encode
            
        Returns:
            Normalized text embedding as numpy array
            
        Raises:
            CLIPEncodingError: If encoding fails
            
        Example:
            >>> encoder = CLIPEncoder()
            >>> embedding = encoder.encode_text("a photo of a cat")
            >>> print(f"Text embedding shape: {embedding.shape}")
        """
        if not text or not text.strip():
            raise CLIPEncodingError("Text input cannot be empty")
        
        try:
            # Check cache
            cache_key = self._get_cache_key(text)
            cached_embedding = self._check_cache(cache_key)
            if cached_embedding is not None:
                return cached_embedding
            
            # Tokenize text
            text_tokens = clip.tokenize([text]).to(self.device)
            
            # Generate embedding
            start_time = time.time()
            with torch.no_grad():
                if hasattr(self.config, 'performance') and self.config.performance.enable_mixed_precision and self.device == "cuda":
                    with torch.cuda.amp.autocast():
                        text_features = self.model.encode_text(text_tokens)
                else:
                    text_features = self.model.encode_text(text_tokens)
                
                # Normalize if configured
                if self.config.normalize_embeddings:
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            inference_time = time.time() - start_time
            self._performance_stats["total_inference_time"] += inference_time
            self._performance_stats["texts_processed"] += 1
            
            # Convert to numpy
            embedding = text_features.cpu().numpy().squeeze()
            
            # Store in cache
            self._store_cache(cache_key, embedding)
            
            logger.debug(f"Encoded text in {inference_time:.3f}s, shape: {embedding.shape}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to encode text: {e}")
            raise CLIPEncodingError(f"Text encoding failed: {e}")
    
    def encode_texts_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> List[np.ndarray]:
        """Encode multiple texts in batches.
        
        Args:
            texts: List of text strings to encode
            batch_size: Batch size for processing (uses config default if None)
            
        Returns:
            List of normalized text embeddings
            
        Raises:
            CLIPEncodingError: If batch encoding fails
            
        Example:
            >>> encoder = CLIPEncoder()
            >>> embeddings = encoder.encode_texts_batch(["cat", "dog", "bird"])
            >>> print(f"Encoded {len(embeddings)} texts")
        """
        if not texts:
            return []
        
        batch_size = batch_size or self.config.batch_size
        embeddings = []
        
        logger.info(f"Encoding {len(texts)} texts in batches of {batch_size}")
        
        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_embeddings = []
                
                # Process each text in the batch
                for text in batch:
                    embedding = self.encode_text(text)
                    batch_embeddings.append(embedding)
                
                embeddings.extend(batch_embeddings)
                
                if len(embeddings) % 100 == 0:
                    logger.info(f"Processed {len(embeddings)}/{len(texts)} texts")
            
            logger.info(f"Successfully encoded {len(embeddings)} texts")
            return embeddings
            
        except Exception as e:
            logger.error(f"Batch text encoding failed: {e}")
            raise CLIPEncodingError(f"Batch encoding failed: {e}")
    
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
            CLIPEncodingError: If similarity calculation fails
            
        Example:
            >>> encoder = CLIPEncoder()
            >>> img_emb = encoder.encode_image("cat.jpg")
            >>> text_emb = encoder.encode_text("a cat")
            >>> similarity = encoder.calculate_similarity(img_emb, text_emb)
            >>> print(f"Similarity: {similarity:.3f}")
        """
        try:
            if embedding1.shape != embedding2.shape:
                raise CLIPEncodingError(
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
                return max(0.0, min(1.0, (similarity + 1) / 2))
                
            elif method == "dot":
                # Dot product similarity
                return float(np.dot(embedding1, embedding2))
            else:
                raise CLIPEncodingError(f"Unsupported similarity method: {method}")
                
        except Exception as e:
            logger.error(f"Similarity calculation failed: {e}")
            raise CLIPEncodingError(f"Similarity calculation failed: {e}")
    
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
            >>> encoder = CLIPEncoder()
            >>> query = encoder.encode_text("red car")
            >>> candidates = [encoder.encode_image(f"car_{i}.jpg") for i in range(10)]
            >>> results = encoder.find_most_similar(query, candidates, top_k=3)
            >>> for idx, score in results:
            ...     print(f"Image {idx}: {score:.3f}")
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
    
    def get_performance_stats(self) -> Dict[str, Union[int, float]]:
        """Get performance statistics.
        
        Returns:
            Dictionary with performance metrics
            
        Example:
            >>> encoder = CLIPEncoder()
            >>> # ... process some images and texts ...
            >>> stats = encoder.get_performance_stats()
            >>> print(f"Processed {stats['images_processed']} images")
        """
        stats = self._performance_stats.copy()
        
        # Calculate derived metrics
        total_processed = stats["images_processed"] + stats["texts_processed"]
        if total_processed > 0:
            stats["avg_inference_time"] = stats["total_inference_time"] / total_processed
            stats["cache_hit_rate"] = stats["cache_hits"] / total_processed
        else:
            stats["avg_inference_time"] = 0.0
            stats["cache_hit_rate"] = 0.0
        
        return stats
    
    def clear_cache(self) -> None:
        """Clear the embedding cache.
        
        Example:
            >>> encoder = CLIPEncoder()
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
            >>> encoder = CLIPEncoder()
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
                    self.model.cpu()
                    torch.cuda.empty_cache()
                except Exception:
                    pass  # Ignore cleanup errors