"""Model configuration and settings for AI models.

This module provides configuration classes for different AI models
including CLIP encoders and text encoders with device management
and performance optimization settings.
"""

import logging
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from pydantic import BaseModel, Field, field_validator, ConfigDict

from src.utils.logging import get_logger

logger = get_logger(__name__)


class DeviceType(str, Enum):
    """Supported device types for model inference."""
    
    CUDA = "cuda"
    CPU = "cpu"
    MPS = "mps"  # Apple Metal Performance Shaders
    AUTO = "auto"


class CLIPModelVariant(str, Enum):
    """Supported CLIP model variants."""
    
    VIT_B_32 = "ViT-B/32"
    VIT_B_16 = "ViT-B/16"
    VIT_L_14 = "ViT-L/14"
    VIT_L_14_336 = "ViT-L/14@336px"
    RN50 = "RN50"
    RN101 = "RN101"
    RN50x4 = "RN50x4"
    RN50x16 = "RN50x16"
    RN50x64 = "RN50x64"


class TextModelVariant(str, Enum):
    """Supported sentence transformer model variants."""
    
    ALL_MINILM_L6_V2 = "all-MiniLM-L6-v2"
    ALL_MPNET_BASE_V2 = "all-mpnet-base-v2"
    MULTI_QA_MINILM_L6_COS_V1 = "multi-qa-MiniLM-L6-cos-v1"
    ALL_DISTILROBERTA_V1 = "all-distilroberta-v1"
    PARAPHRASE_MULTILINGUAL_MINILM_L12_V2 = "paraphrase-multilingual-MiniLM-L12-v2"


class ModelDimensions:
    """Model embedding dimensions mapping."""
    
    CLIP_DIMENSIONS = {
        CLIPModelVariant.VIT_B_32: 512,
        CLIPModelVariant.VIT_B_16: 512,
        CLIPModelVariant.VIT_L_14: 768,
        CLIPModelVariant.VIT_L_14_336: 768,
        CLIPModelVariant.RN50: 1024,
        CLIPModelVariant.RN101: 512,
        CLIPModelVariant.RN50x4: 640,
        CLIPModelVariant.RN50x16: 768,
        CLIPModelVariant.RN50x64: 1024,
    }
    
    TEXT_DIMENSIONS = {
        TextModelVariant.ALL_MINILM_L6_V2: 384,
        TextModelVariant.ALL_MPNET_BASE_V2: 768,
        TextModelVariant.MULTI_QA_MINILM_L6_COS_V1: 384,
        TextModelVariant.ALL_DISTILROBERTA_V1: 768,
        TextModelVariant.PARAPHRASE_MULTILINGUAL_MINILM_L12_V2: 384,
    }


class DeviceManager:
    """Manages device selection and availability."""
    
    @staticmethod
    def get_available_device(preferred_device: DeviceType = DeviceType.AUTO) -> str:
        """Get the best available device for model inference.
        
        Args:
            preferred_device: Preferred device type
            
        Returns:
            Device string (cuda, mps, or cpu)
            
        Example:
            >>> device = DeviceManager.get_available_device(DeviceType.CUDA)
            >>> print(f"Using device: {device}")
        """
        if preferred_device == DeviceType.AUTO:
            if torch.cuda.is_available():
                device = "cuda"
                logger.info(f"CUDA available with {torch.cuda.device_count()} GPU(s)")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
                logger.info("Apple MPS available")
            else:
                device = "cpu"
                logger.info("Using CPU for inference")
        else:
            device = preferred_device.value
            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available, falling back to CPU")
                device = "cpu"
            elif device == "mps" and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                logger.warning("MPS requested but not available, falling back to CPU")
                device = "cpu"
        
        return device
    
    @staticmethod
    def get_device_memory_info(device: str) -> Dict[str, int]:
        """Get memory information for the specified device.
        
        Args:
            device: Device string
            
        Returns:
            Dictionary with memory information
        """
        if device == "cuda" and torch.cuda.is_available():
            return {
                "total_memory": torch.cuda.get_device_properties(0).total_memory,
                "allocated_memory": torch.cuda.memory_allocated(0),
                "cached_memory": torch.cuda.memory_reserved(0),
            }
        return {"total_memory": 0, "allocated_memory": 0, "cached_memory": 0}


class CLIPConfig(BaseModel):
    """Configuration for CLIP encoder models."""
    
    variant: CLIPModelVariant = Field(
        default=CLIPModelVariant.VIT_B_32,
        description="CLIP model variant to use",
        alias="model_name"
    )
    
    @property
    def model_name(self) -> CLIPModelVariant:
        """Alias for variant to maintain backward compatibility."""
        return self.variant
    device: DeviceType = Field(
        default=DeviceType.AUTO,
        description="Device to use for inference"
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Batch size for processing"
    )
    image_size: Tuple[int, int] = Field(
        default=(224, 224),
        description="Input image size (height, width)"
    )
    normalize_embeddings: bool = Field(
        default=True,
        description="Whether to normalize embeddings"
    )
    cache_embeddings: bool = Field(
        default=False,
        description="Whether to cache embeddings in memory"
    )
    max_cache_size: int = Field(
        default=1000,
        ge=0,
        description="Maximum number of embeddings to cache"
    )
    
    @field_validator("image_size")
    @classmethod
    def validate_image_size(cls, v):
        """Validate image size is positive."""
        height, width = v
        if height <= 0 or width <= 0:
            raise ValueError("Image dimensions must be positive")
        return v
    
    @property
    def embedding_dimension(self) -> int:
        """Get embedding dimension for this model."""
        return ModelDimensions.CLIP_DIMENSIONS[self.variant]
    
    @property
    def actual_device(self) -> str:
        """Get the actual device that will be used."""
        return DeviceManager.get_available_device(self.device)


class TextEncoderConfig(BaseModel):
    """Configuration for text encoder models."""
    
    variant: TextModelVariant = Field(
        default=TextModelVariant.ALL_MINILM_L6_V2,
        description="Text encoder model variant to use",
        alias="model_name"
    )
    
    @property
    def model_name(self) -> TextModelVariant:
        """Alias for variant to maintain backward compatibility."""
        return self.variant
    device: DeviceType = Field(
        default=DeviceType.AUTO,
        description="Device to use for inference"
    )
    batch_size: int = Field(
        default=64,
        ge=1,
        le=512,
        description="Batch size for processing"
    )
    max_sequence_length: int = Field(
        default=512,
        ge=1,
        le=2048,
        description="Maximum sequence length for tokenization"
    )
    normalize_embeddings: bool = Field(
        default=True,
        description="Whether to normalize embeddings"
    )
    cache_embeddings: bool = Field(
        default=False,
        description="Whether to cache embeddings in memory"
    )
    max_cache_size: int = Field(
        default=5000,
        ge=0,
        description="Maximum number of embeddings to cache"
    )
    
    @property
    def embedding_dimension(self) -> int:
        """Get embedding dimension for this model."""
        return ModelDimensions.TEXT_DIMENSIONS[self.variant]
    
    @property
    def actual_device(self) -> str:
        """Get the actual device that will be used."""
        return DeviceManager.get_available_device(self.device)


class ModelManagerConfig(BaseModel):
    """Configuration for the model manager."""
    
    cache_dir: Path = Field(
        default=Path.home() / ".cache" / "media-vectorizer" / "models",
        description="Directory to cache downloaded models"
    )
    enable_model_caching: bool = Field(
        default=True,
        description="Whether to cache loaded models in memory"
    )
    max_models_in_memory: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of models to keep in memory"
    )
    memory_cleanup_threshold: float = Field(
        default=0.8,
        ge=0.1,
        le=0.95,
        description="Memory usage threshold to trigger cleanup"
    )
    load_timeout: int = Field(
        default=300,
        ge=30,
        le=1800,
        description="Timeout for model loading in seconds",
        alias="model_load_timeout"
    )
    
    @property
    def model_load_timeout(self) -> int:
        """Alias for load_timeout to maintain backward compatibility."""
        return self.load_timeout
    enable_performance_monitoring: bool = Field(
        default=True,
        description="Whether to monitor model performance metrics"
    )
    
    @field_validator("cache_dir")
    @classmethod
    def validate_cache_dir(cls, v):
        """Ensure cache directory exists."""
        v.mkdir(parents=True, exist_ok=True)
        return v


class PerformanceConfig(BaseModel):
    """Performance optimization configuration."""
    
    enable_mixed_precision: bool = Field(
        default=True,
        description="Enable mixed precision training/inference"
    )
    enable_torch_compile: bool = Field(
        default=False,
        description="Enable PyTorch 2.0 compilation (experimental)"
    )
    num_threads: Optional[int] = Field(
        default=None,
        ge=1,
        description="Number of threads for CPU inference"
    )
    enable_memory_efficient_attention: bool = Field(
        default=True,
        description="Enable memory efficient attention mechanisms"
    )
    gradient_checkpointing: bool = Field(
        default=False,
        description="Enable gradient checkpointing to save memory"
    )
    
    @field_validator("num_threads")
    @classmethod
    def validate_num_threads(cls, v):
        """Validate number of threads."""
        if v is not None:
            try:
                available_threads = torch.get_num_threads()
                if isinstance(available_threads, int) and v > available_threads:
                    logger.warning(f"Requested {v} threads, but only {available_threads} available")
            except (AttributeError, TypeError):
                # Skip validation if torch is mocked or unavailable
                pass
        return v


class ModelConfig(BaseModel):
    """Main model configuration combining all model settings."""
    
    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True
    )
    
    clip: CLIPConfig = Field(default_factory=CLIPConfig)
    text_encoder: TextEncoderConfig = Field(default_factory=TextEncoderConfig)
    manager: ModelManagerConfig = Field(
        default_factory=ModelManagerConfig,
        alias="model_manager"
    )
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    
    @property
    def model_manager(self) -> ModelManagerConfig:
        """Alias for manager to maintain backward compatibility."""
        return self.manager


def get_model_config() -> ModelConfig:
    """Get the default model configuration.
    
    Returns:
        ModelConfig instance with default settings
        
    Example:
        >>> config = get_model_config()
        >>> print(f"CLIP model: {config.clip.variant}")
        >>> print(f"Text model: {config.text_encoder.variant}")
    """
    return ModelConfig()


def validate_model_compatibility(clip_config: CLIPConfig, text_config: TextEncoderConfig) -> bool:
    """Validate that model configurations are compatible.
    
    Args:
        clip_config: CLIP model configuration
        text_config: Text encoder configuration
        
    Returns:
        True if configurations are compatible
        
    Raises:
        ValueError: If configurations are incompatible
    """
    # Check device compatibility
    clip_device = clip_config.actual_device
    text_device = text_config.actual_device
    
    if clip_device != text_device:
        logger.warning(f"Different devices: CLIP on {clip_device}, Text on {text_device}")
    
    # Check memory requirements
    if clip_device == "cuda":
        memory_info = DeviceManager.get_device_memory_info(clip_device)
        total_memory_gb = memory_info["total_memory"] / (1024**3)
        
        # Rough memory estimates (in GB)
        clip_memory_req = {
            CLIPModelVariant.VIT_B_32: 1.0,
            CLIPModelVariant.VIT_B_16: 1.2,
            CLIPModelVariant.VIT_L_14: 2.5,
            CLIPModelVariant.RN50: 1.5,
            CLIPModelVariant.RN101: 2.0,
        }.get(clip_config.variant, 2.0)
        
        text_memory_req = {
            TextModelVariant.ALL_MINILM_L6_V2: 0.5,
            TextModelVariant.ALL_MPNET_BASE_V2: 1.0,
            TextModelVariant.ALL_DISTILROBERTA_V1: 1.2,
        }.get(text_config.variant, 1.0)
        
        total_required = clip_memory_req + text_memory_req
        
        if total_required > total_memory_gb * 0.8:  # Leave 20% buffer
            raise ValueError(
                f"Insufficient GPU memory: need ~{total_required:.1f}GB, "
                f"available ~{total_memory_gb:.1f}GB"
            )
    
    return True