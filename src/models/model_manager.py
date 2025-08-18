"""Model manager for centralized AI model loading and management.

This module provides centralized management of AI models including
CLIP encoders and text encoders with caching, device management,
and performance monitoring.
"""

import gc
import psutil
import threading
import time
from typing import Dict, Optional, Tuple, Union

import torch

from src.models.clip_encoder import CLIPEncoder
from src.models.config import (
    CLIPConfig,
    CLIPModelVariant,
    DeviceManager,
    ModelConfig,
    ModelManagerConfig,
    TextEncoderConfig,
    TextModelVariant,
)
from src.models.text_encoder import TextEncoder
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ModelManagerError(Exception):
    """Exception raised when model management operations fail."""
    pass


class ModelManager:
    """Centralized manager for AI models with caching and resource management.
    
    This class provides a singleton interface for loading and managing
    AI models with automatic caching, device management, and memory cleanup.
    
    Example:
        >>> manager = ModelManager()
        >>> 
        >>> # Get CLIP encoder
        >>> clip_encoder = manager.get_clip_encoder()
        >>> 
        >>> # Get text encoder
        >>> text_encoder = manager.get_text_encoder()
        >>> 
        >>> # Get custom model
        >>> custom_clip = manager.get_clip_encoder(
        ...     CLIPConfig(model_name=CLIPModelVariant.VIT_L_14)
        ... )
        >>> 
        >>> # Monitor performance
        >>> stats = manager.get_performance_stats()
        >>> print(f"Memory usage: {stats['memory_usage_mb']:.1f}MB")
    """
    
    _instance = None
    _initialization_lock = threading.Lock()
    
    def __new__(cls, config: Optional[ModelManagerConfig] = None):
        """Singleton pattern implementation."""
        if cls._instance is None:
            with cls._initialization_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, config: Optional[ModelManagerConfig] = None):
        """Initialize model manager with configuration.
        
        Args:
            config: Model manager configuration
        """
        # Prevent re-initialization of singleton
        if hasattr(self, '_initialized'):
            return
        
        # Use the class initialization lock for thread safety during init
        with self.__class__._initialization_lock:
            # Double-check initialization to avoid race conditions
            if hasattr(self, '_initialized'):
                return
                
            self.config = config or ModelManagerConfig()
            self._model_cache: Dict[str, Union[CLIPEncoder, TextEncoder]] = {}
            self._model_configs: Dict[str, Union[CLIPConfig, TextEncoderConfig]] = {}
            self._load_times: Dict[str, float] = {}
            self._access_times: Dict[str, float] = {}
            self._performance_stats = {
                "models_loaded": 0,
                "cache_hits": 0,
                "cache_misses": 0,
                "memory_cleanups": 0,
                "total_load_time": 0.0,
            }
            # Create a separate operational lock to prevent deadlocks
            self._lock = threading.Lock()
            self._initialized = True
            logger.debug(f"ModelManager initialized")
        
        logger.info(f"Model manager initialized with cache dir: {self.config.cache_dir}")
        
        # Set up performance monitoring
        if self.config.enable_performance_monitoring:
            self._start_monitoring()
    
    def _start_monitoring(self) -> None:
        """Start background performance monitoring."""
        def monitor():
            while True:
                try:
                    self._check_memory_usage()
                    time.sleep(30)  # Check every 30 seconds
                except Exception as e:
                    logger.warning(f"Performance monitoring error: {e}")
                    time.sleep(60)  # Wait longer on error
        
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        logger.info("Performance monitoring started")
    
    def _check_memory_usage(self) -> None:
        """Check memory usage and cleanup if necessary."""
        try:
            # Get system memory usage
            memory_percent = psutil.virtual_memory().percent
            
            if memory_percent > self.config.memory_cleanup_threshold * 100:
                logger.warning(f"High memory usage detected: {memory_percent:.1f}%")
                self._cleanup_least_used_models()
        except Exception as e:
            logger.warning(f"Memory check failed: {e}")
    
    def _cleanup_least_used_models(self) -> None:
        """Clean up least recently used models to free memory."""
        with self._lock:
            if len(self._model_cache) <= 1:
                return  # Keep at least one model
            
            # Calculate how many models to remove
            models_to_remove = len(self._model_cache) - self.config.max_models_in_memory
            if models_to_remove <= 0:
                return
            
            # Sort models by access time (oldest first)
            if not self._access_times:
                return
                
            sorted_models = sorted(
                self._access_times.items(),
                key=lambda x: x[1]
            )
            
            # Remove the oldest models (but keep at least one)
            for i in range(min(models_to_remove, len(sorted_models) - 1)):
                model_key = sorted_models[i][0]
                self._unload_model(model_key)
            
            # Force garbage collection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self._performance_stats["memory_cleanups"] += 1

    def _check_cache_size_limit(self) -> None:
        """Check and enforce cache size limits."""
        if len(self._model_cache) > self.config.max_models_in_memory:
            self._cleanup_least_used_models()

    def _evict_oldest_model(self) -> None:
        """Evict the oldest model from cache."""
        if not self._access_times:
            return
            
        # Find oldest model by access time
        oldest_key = min(self._access_times.items(), key=lambda x: x[1])[0]
        self._unload_model(oldest_key)
    
    def _unload_model(self, model_key: str) -> None:
        """Unload a specific model from cache.
        
        Args:
            model_key: Key of model to unload
        """
        if model_key in self._model_cache:
            model = self._model_cache[model_key]
            
            # Cleanup model resources
            if hasattr(model, '__del__'):
                try:
                    model.__del__()
                except Exception:
                    pass  # Ignore cleanup errors
            
            # Remove from caches
            del self._model_cache[model_key]
            if model_key in self._model_configs:
                del self._model_configs[model_key]
            if model_key in self._load_times:
                del self._load_times[model_key]
            if model_key in self._access_times:
                del self._access_times[model_key]
    
    def _generate_model_key(
        self,
        model_type: str,
        config: Union[CLIPConfig, TextEncoderConfig]
    ) -> str:
        """Generate unique key for model configuration.
        
        Args:
            model_type: Type of model ("clip" or "text")
            config: Model configuration
            
        Returns:
            Unique model key
        """
        if model_type == "clip":
            return f"clip_{config.variant.value}_{config.device.value}"
        elif model_type == "text":
            return f"text_{config.variant.value}_{config.device.value}"
        else:
            raise ModelManagerError(f"Unknown model type: {model_type}")
    
    def get_clip_encoder(self, config: Optional[CLIPConfig] = None) -> CLIPEncoder:
        """Get CLIP encoder instance with caching.
        
        Args:
            config: CLIP configuration (uses default if None)
            
        Returns:
            CLIP encoder instance
            
        Raises:
            ModelManagerError: If model loading fails
            
        Example:
            >>> manager = ModelManager()
            >>> encoder = manager.get_clip_encoder()
            >>> embedding = encoder.encode_image("image.jpg")
        """
        config = config or CLIPConfig()
        model_key = self._generate_model_key("clip", config)
        
        with self._lock:
            # Check cache
            if model_key in self._model_cache:
                self._access_times[model_key] = time.time()
                self._performance_stats["cache_hits"] += 1
                logger.debug(f"Cache hit for CLIP model: {model_key}")
                return self._model_cache[model_key]
            
            # Load new model
            try:
                start_time = time.time()
                logger.info(f"Loading CLIP model: {config.variant.value}")
                
                encoder = CLIPEncoder(config)
                
                load_time = time.time() - start_time
                
                # Cache the model
                if self.config.enable_model_caching:
                    # Check if we need to free space before adding
                    # Trigger cleanup BEFORE we would exceed the limit
                    if len(self._model_cache) >= self.config.max_models_in_memory:
                        self._evict_oldest_model()
                    
                    self._model_cache[model_key] = encoder
                    self._model_configs[model_key] = config
                    self._load_times[model_key] = load_time
                    self._access_times[model_key] = time.time()
                
                self._performance_stats["models_loaded"] += 1
                self._performance_stats["cache_misses"] += 1
                self._performance_stats["total_load_time"] += load_time
                
                logger.info(f"CLIP model loaded in {load_time:.2f}s")
                return encoder
                
            except Exception as e:
                logger.error(f"Failed to load CLIP model: {e}")
                raise ModelManagerError(f"CLIP model loading failed: {e}")
    
    def get_text_encoder(self, config: Optional[TextEncoderConfig] = None) -> TextEncoder:
        """Get text encoder instance with caching.
        
        Args:
            config: Text encoder configuration (uses default if None)
            
        Returns:
            Text encoder instance
            
        Raises:
            ModelManagerError: If model loading fails
            
        Example:
            >>> manager = ModelManager()
            >>> encoder = manager.get_text_encoder()
            >>> embedding = encoder.encode_text("Hello world")
        """
        config = config or TextEncoderConfig()
        model_key = self._generate_model_key("text", config)
        
        with self._lock:
            # Check cache
            if model_key in self._model_cache:
                self._access_times[model_key] = time.time()
                self._performance_stats["cache_hits"] += 1
                logger.debug(f"Cache hit for text model: {model_key}")
                return self._model_cache[model_key]
            
            # Load new model
            try:
                start_time = time.time()
                logger.info(f"Loading text model: {config.variant.value}")
                
                encoder = TextEncoder(config)
                
                load_time = time.time() - start_time
                
                # Cache the model
                if self.config.enable_model_caching:
                    # Check if we need to free space before adding
                    # Trigger cleanup BEFORE we would exceed the limit
                    if len(self._model_cache) >= self.config.max_models_in_memory:
                        self._evict_oldest_model()
                    
                    self._model_cache[model_key] = encoder
                    self._model_configs[model_key] = config
                    self._load_times[model_key] = load_time
                    self._access_times[model_key] = time.time()
                
                self._performance_stats["models_loaded"] += 1
                self._performance_stats["cache_misses"] += 1
                self._performance_stats["total_load_time"] += load_time
                
                logger.info(f"Text model loaded in {load_time:.2f}s")
                return encoder
                
            except Exception as e:
                logger.error(f"Failed to load text model: {e}")
                raise ModelManagerError(f"Text model loading failed: {e}")
    
    def get_model_pair(
        self,
        clip_config: Optional[CLIPConfig] = None,
        text_config: Optional[TextEncoderConfig] = None
    ) -> Tuple[CLIPEncoder, TextEncoder]:
        """Get both CLIP and text encoders as a pair.
        
        Args:
            clip_config: CLIP configuration
            text_config: Text encoder configuration
            
        Returns:
            Tuple of (CLIP encoder, text encoder)
            
        Example:
            >>> manager = ModelManager()
            >>> clip_encoder, text_encoder = manager.get_model_pair()
            >>> # Use both encoders...
        """
        clip_encoder = self.get_clip_encoder(clip_config)
        text_encoder = self.get_text_encoder(text_config)
        return clip_encoder, text_encoder
    
    def preload_models(
        self,
        clip_variants: Optional[list] = None,
        text_variants: Optional[list] = None
    ) -> None:
        """Preload multiple model variants for faster access.
        
        Args:
            clip_variants: List of CLIP model variants to preload
            text_variants: List of text model variants to preload
            
        Example:
            >>> manager = ModelManager()
            >>> manager.preload_models(
            ...     clip_variants=[CLIPModelVariant.VIT_B_32, CLIPModelVariant.VIT_L_14],
            ...     text_variants=[TextModelVariant.ALL_MINILM_L6_V2]
            ... )
        """
        logger.info("Starting model preloading...")
        
        # Preload CLIP models
        if clip_variants:
            for variant in clip_variants:
                try:
                    config = CLIPConfig(variant=variant)
                    self.get_clip_encoder(config)
                    logger.info(f"Preloaded CLIP model: {variant.value}")
                except Exception as e:
                    logger.warning(f"Failed to preload CLIP model {variant.value}: {e}")
        
        # Preload text models
        if text_variants:
            for variant in text_variants:
                try:
                    config = TextEncoderConfig(variant=variant)
                    self.get_text_encoder(config)
                    logger.info(f"Preloaded text model: {variant.value}")
                except Exception as e:
                    logger.warning(f"Failed to preload text model {variant.value}: {e}")
        
        logger.info("Model preloading completed")
    
    def clear_cache(self) -> None:
        """Clear all cached models.
        
        Example:
            >>> manager = ModelManager()
            >>> manager.clear_cache()
            >>> print("All models cleared from cache")
        """
        # Use a timeout to prevent hanging during cleanup
        lock_acquired = False
        try:
            lock_acquired = self._lock.acquire(timeout=1.0)
            if lock_acquired:
                model_keys = list(self._model_cache.keys())
                for model_key in model_keys:
                    self._unload_model(model_key)
                
                # Force garbage collection
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                logger.info("All models cleared from cache")
            else:
                logger.warning("Could not acquire lock for cache clearing within timeout")
                # Force clear without lock as fallback
                self._model_cache.clear()
                self._model_configs.clear()
                self._load_times.clear()
                self._access_times.clear()
        except Exception as e:
            logger.warning(f"Error during cache clearing: {e}")
        finally:
            if lock_acquired:
                self._lock.release()
    
    def get_cached_models(self) -> Dict[str, Dict[str, Union[str, float]]]:
        """Get information about currently cached models.
        
        Returns:
            Dictionary with model information
            
        Example:
            >>> manager = ModelManager()
            >>> models = manager.get_cached_models()
            >>> for key, info in models.items():
            ...     print(f"{key}: loaded {info['load_time']:.2f}s ago")
        """
        with self._lock:
            models_info = {}
            current_time = time.time()
            
            for model_key in self._model_cache.keys():
                config = self._model_configs.get(model_key)
                load_time = self._load_times.get(model_key, 0)
                access_time = self._access_times.get(model_key, 0)
                
                models_info[model_key] = {
                    "model_name": config.variant.value if config else "unknown",
                    "device": config.actual_device if config else "unknown",
                    "load_time": load_time,
                    "last_access": current_time - access_time,
                    "memory_cached": True
                }
            
            return models_info
    
    def get_performance_stats(self) -> Dict[str, Union[int, float]]:
        """Get performance statistics.
        
        Returns:
            Dictionary with performance metrics
            
        Example:
            >>> manager = ModelManager()
            >>> stats = manager.get_performance_stats()
            >>> print(f"Cache hit rate: {stats['cache_hit_rate']:.2%}")
        """
        stats = self._performance_stats.copy()
        
        # Calculate derived metrics
        total_requests = stats["cache_hits"] + stats["cache_misses"]
        if total_requests > 0:
            stats["cache_hit_rate"] = stats["cache_hits"] / total_requests
        else:
            stats["cache_hit_rate"] = 0.0
        
        if stats["models_loaded"] > 0:
            stats["avg_load_time"] = stats["total_load_time"] / stats["models_loaded"]
        else:
            stats["avg_load_time"] = 0.0
        
        # Add system metrics
        try:
            memory_info = psutil.virtual_memory()
            stats["system_memory_percent"] = memory_info.percent
            stats["system_memory_available_gb"] = memory_info.available / (1024**3)
            
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory
                gpu_allocated = torch.cuda.memory_allocated(0)
                stats["gpu_memory_total_gb"] = gpu_memory / (1024**3)
                stats["gpu_memory_allocated_gb"] = gpu_allocated / (1024**3)
                stats["gpu_memory_percent"] = (gpu_allocated / gpu_memory) * 100
        except Exception as e:
            logger.warning(f"Failed to get system metrics: {e}")
        
        stats["cached_models_count"] = len(self._model_cache)
        
        return stats
    
    def get_device_info(self) -> Dict[str, Union[str, int, float]]:
        """Get information about available devices.
        
        Returns:
            Dictionary with device information
            
        Example:
            >>> manager = ModelManager()
            >>> info = manager.get_device_info()
            >>> print(f"Best device: {info['recommended_device']}")
        """
        info = {
            "cpu_available": True,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(),
        }
        
        if info["cuda_available"]:
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            memory_info = DeviceManager.get_device_memory_info("cuda")
            info["cuda_memory_total_gb"] = memory_info["total_memory"] / (1024**3)
            info["cuda_memory_allocated_gb"] = memory_info["allocated_memory"] / (1024**3)
        
        # Recommend best device
        recommended = DeviceManager.get_available_device()
        info["recommended_device"] = recommended
        
        return info
    
    def validate_model_compatibility(
        self,
        clip_config: CLIPConfig,
        text_config: TextEncoderConfig
    ) -> bool:
        """Validate that model configurations are compatible.
        
        Args:
            clip_config: CLIP configuration
            text_config: Text encoder configuration
            
        Returns:
            True if compatible
            
        Raises:
            ModelManagerError: If configurations are incompatible
        """
        try:
            from src.models.config import validate_model_compatibility
            return validate_model_compatibility(clip_config, text_config)
        except Exception as e:
            raise ModelManagerError(f"Model compatibility validation failed: {e}")
    
    def __del__(self):
        """Cleanup resources when manager is destroyed."""
        # Don't try to acquire locks in destructor to avoid deadlocks
        try:
            if hasattr(self, '_model_cache'):
                self._model_cache.clear()
            if hasattr(self, '_model_configs'):
                self._model_configs.clear()
            if hasattr(self, '_load_times'):
                self._load_times.clear()
            if hasattr(self, '_access_times'):
                self._access_times.clear()
        except Exception:
            pass  # Ignore cleanup errors during destruction


# Global model manager instance
_global_manager: Optional[ModelManager] = None


def get_model_manager(config: Optional[ModelManagerConfig] = None) -> ModelManager:
    """Get the global model manager instance.
    
    Args:
        config: Model manager configuration (only used on first call)
        
    Returns:
        Global model manager instance
        
    Example:
        >>> manager = get_model_manager()
        >>> clip_encoder = manager.get_clip_encoder()
    """
    global _global_manager
    if _global_manager is None:
        _global_manager = ModelManager(config)
    return _global_manager


def reset_model_manager() -> None:
    """Reset the global model manager (mainly for testing).
    
    Example:
        >>> reset_model_manager()
        >>> # Manager will be recreated on next get_model_manager() call
    """
    global _global_manager
    
    # Try to acquire the lock with a timeout to prevent hanging during tests
    try:
        lock_acquired = ModelManager._initialization_lock.acquire(timeout=1.0)
        if lock_acquired:
            try:
                if _global_manager is not None:
                    _global_manager.clear_cache()
                    _global_manager = None
                # Also reset the class singleton
                ModelManager._instance = None
            finally:
                ModelManager._initialization_lock.release()
        else:
            # If we can't acquire the lock, force reset (for testing)
            _global_manager = None
            ModelManager._instance = None
    except Exception:
        # If anything goes wrong, force reset (for testing)
        _global_manager = None
        ModelManager._instance = None