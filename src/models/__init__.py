"""AI model wrappers and utilities.

This package contains wrappers for AI models including CLIP encoders,
sentence transformers, and other machine learning models used for
generating embeddings from media content.
"""

from typing import List

# Import main classes
from src.models.clip_encoder import CLIPEncoder, CLIPEncodingError
from src.models.config import (
    CLIPConfig,
    CLIPModelVariant,
    DeviceManager,
    DeviceType,
    ModelConfig,
    ModelDimensions,
    ModelManagerConfig,
    PerformanceConfig,
    TextEncoderConfig,
    TextModelVariant,
    get_model_config,
    validate_model_compatibility,
)
from src.models.model_manager import (
    ModelManager,
    ModelManagerError,
    get_model_manager,
    reset_model_manager,
)
from src.models.text_encoder import TextEncoder, TextEncodingError, TextPreprocessor

__all__: List[str] = [
    # Main encoder classes
    "CLIPEncoder",
    "TextEncoder",
    "ModelManager",
    
    # Configuration classes
    "CLIPConfig",
    "TextEncoderConfig",
    "ModelConfig",
    "ModelManagerConfig",
    "PerformanceConfig",
    
    # Enums and utilities
    "CLIPModelVariant",
    "TextModelVariant",
    "DeviceType",
    "DeviceManager",
    "ModelDimensions",
    "TextPreprocessor",
    
    # Exception classes
    "CLIPEncodingError",
    "TextEncodingError",
    "ModelManagerError",
    
    # Utility functions
    "get_model_config",
    "validate_model_compatibility",
    "get_model_manager",
    "reset_model_manager",
]