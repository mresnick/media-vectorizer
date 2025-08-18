"""Unit tests for model configuration without external dependencies."""

import pytest
from pathlib import Path
from unittest.mock import patch
import sys

# Create mock modules
class MockModule:
    def __getattr__(self, name):
        return MockModule()
    
    def __call__(self, *args, **kwargs):
        return MockModule()

# Mock the external dependencies before importing our modules
mock_torch = MockModule()
mock_torch.cuda.is_available = lambda: False
mock_torch.cuda.device_count = lambda: 0
mock_torch.get_num_threads = lambda: 4

sys.modules['clip'] = MockModule()
sys.modules['sentence_transformers'] = MockModule()
sys.modules['torch'] = mock_torch
sys.modules['torch.cuda'] = mock_torch.cuda
sys.modules['torch.backends'] = MockModule()
sys.modules['torch.backends.mps'] = MockModule()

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
)


class TestModelDimensions:
    """Test cases for model dimensions."""
    
    def test_clip_dimensions(self):
        """Test CLIP model dimensions mapping."""
        assert ModelDimensions.CLIP_DIMENSIONS[CLIPModelVariant.VIT_B_32] == 512
        assert ModelDimensions.CLIP_DIMENSIONS[CLIPModelVariant.VIT_B_16] == 512
        assert ModelDimensions.CLIP_DIMENSIONS[CLIPModelVariant.VIT_L_14] == 768
        assert ModelDimensions.CLIP_DIMENSIONS[CLIPModelVariant.RN50] == 1024
    
    def test_text_dimensions(self):
        """Test text model dimensions mapping."""
        assert ModelDimensions.TEXT_DIMENSIONS[TextModelVariant.ALL_MINILM_L6_V2] == 384
        assert ModelDimensions.TEXT_DIMENSIONS[TextModelVariant.ALL_MPNET_BASE_V2] == 768
        assert ModelDimensions.TEXT_DIMENSIONS[TextModelVariant.MULTI_QA_MINILM_L6_COS_V1] == 384


class TestDeviceManager:
    """Test cases for device manager."""
    
    @patch('src.models.config.torch.cuda.is_available', return_value=False)
    @patch('torch.cuda.is_available', return_value=False)
    @patch('src.models.config.torch.backends.mps.is_available', return_value=False)
    @patch('torch.backends.mps.is_available', return_value=False)
    def test_get_available_device_cpu_fallback(self, mock_mps, mock_mps2, mock_cuda, mock_cuda2):
        """Test device selection falls back to CPU when CUDA not available."""
        device = DeviceManager.get_available_device(DeviceType.AUTO)
        assert device == "cpu"
        
        device = DeviceManager.get_available_device(DeviceType.CUDA)
        assert device == "cpu"  # Should fallback to CPU
    
    def test_get_available_device_cpu_explicit(self):
        """Test explicit CPU device selection."""
        device = DeviceManager.get_available_device(DeviceType.CPU)
        assert device == "cpu"
    
    def test_get_device_memory_info_cpu(self):
        """Test getting CPU device memory information."""
        memory_info = DeviceManager.get_device_memory_info("cpu")
        
        assert memory_info["total_memory"] == 0
        assert memory_info["allocated_memory"] == 0
        assert memory_info["cached_memory"] == 0


class TestCLIPConfig:
    """Test cases for CLIP configuration."""
    
    def test_default_config(self):
        """Test CLIP configuration with default values."""
        config = CLIPConfig()
        
        assert config.model_name == CLIPModelVariant.VIT_B_32
        assert config.device == DeviceType.AUTO
        assert config.batch_size == 32
        assert config.image_size == (224, 224)
        assert config.normalize_embeddings is True
        assert config.cache_embeddings is False
        assert config.max_cache_size == 1000
    
    def test_custom_config(self):
        """Test CLIP configuration with custom values."""
        config = CLIPConfig(
            model_name=CLIPModelVariant.VIT_L_14,
            device=DeviceType.CPU,
            batch_size=16,
            image_size=(336, 336),
            normalize_embeddings=False,
            cache_embeddings=True,
            max_cache_size=500
        )
        
        assert config.model_name == CLIPModelVariant.VIT_L_14
        assert config.device == DeviceType.CPU
        assert config.batch_size == 16
        assert config.image_size == (336, 336)
        assert config.normalize_embeddings is False
        assert config.cache_embeddings is True
        assert config.max_cache_size == 500
    
    def test_embedding_dimension_property(self):
        """Test embedding dimension property."""
        config = CLIPConfig(model_name=CLIPModelVariant.VIT_B_32)
        assert config.embedding_dimension == 512
        
        config = CLIPConfig(model_name=CLIPModelVariant.VIT_L_14)
        assert config.embedding_dimension == 768
    
    @patch('src.models.config.DeviceManager.get_available_device', return_value="cpu")
    def test_actual_device_property(self, mock_get_device):
        """Test actual device property."""
        config = CLIPConfig(device=DeviceType.AUTO)
        assert config.actual_device == "cpu"  # Should fallback to CPU in test environment
    
    def test_invalid_batch_size(self):
        """Test validation of invalid batch size."""
        with pytest.raises(ValueError):
            CLIPConfig(batch_size=0)
        
        with pytest.raises(ValueError):
            CLIPConfig(batch_size=300)  # Above maximum
    
    def test_invalid_image_size(self):
        """Test validation of invalid image size."""
        with pytest.raises(ValueError):
            CLIPConfig(image_size=(0, 224))
        
        with pytest.raises(ValueError):
            CLIPConfig(image_size=(224, -1))


class TestTextEncoderConfig:
    """Test cases for text encoder configuration."""
    
    def test_default_config(self):
        """Test text encoder configuration with default values."""
        config = TextEncoderConfig()
        
        assert config.model_name == TextModelVariant.ALL_MINILM_L6_V2
        assert config.device == DeviceType.AUTO
        assert config.batch_size == 64
        assert config.max_sequence_length == 512
        assert config.normalize_embeddings is True
        assert config.cache_embeddings is False
        assert config.max_cache_size == 5000
    
    def test_custom_config(self):
        """Test text encoder configuration with custom values."""
        config = TextEncoderConfig(
            model_name=TextModelVariant.ALL_MPNET_BASE_V2,
            device=DeviceType.CPU,
            batch_size=32,
            max_sequence_length=256,
            normalize_embeddings=False,
            cache_embeddings=True,
            max_cache_size=1000
        )
        
        assert config.model_name == TextModelVariant.ALL_MPNET_BASE_V2
        assert config.device == DeviceType.CPU
        assert config.batch_size == 32
        assert config.max_sequence_length == 256
        assert config.normalize_embeddings is False
        assert config.cache_embeddings is True
        assert config.max_cache_size == 1000
    
    def test_embedding_dimension_property(self):
        """Test embedding dimension property."""
        config = TextEncoderConfig(model_name=TextModelVariant.ALL_MINILM_L6_V2)
        assert config.embedding_dimension == 384
        
        config = TextEncoderConfig(model_name=TextModelVariant.ALL_MPNET_BASE_V2)
        assert config.embedding_dimension == 768
    
    @patch('src.models.config.DeviceManager.get_available_device', return_value="cpu")
    def test_actual_device_property(self, mock_get_device):
        """Test actual device property."""
        config = TextEncoderConfig(device=DeviceType.AUTO)
        assert config.actual_device == "cpu"  # Should fallback to CPU in test environment


class TestModelManagerConfig:
    """Test cases for model manager configuration."""
    
    def test_default_config(self):
        """Test model manager configuration with default values."""
        config = ModelManagerConfig()
        
        assert isinstance(config.cache_dir, Path)
        assert config.enable_model_caching is True
        assert config.max_models_in_memory == 3
        assert config.memory_cleanup_threshold == 0.8
        assert config.model_load_timeout == 300
        assert config.enable_performance_monitoring is True


class TestModelConfig:
    """Test cases for main model configuration."""
    
    def test_default_config(self):
        """Test model configuration with default values."""
        config = ModelConfig()
        
        assert isinstance(config.clip, CLIPConfig)
        assert isinstance(config.text_encoder, TextEncoderConfig)
        assert isinstance(config.model_manager, ModelManagerConfig)
        assert isinstance(config.performance, PerformanceConfig)


class TestConfigUtilityFunctions:
    """Test cases for configuration utility functions."""
    
    def test_get_model_config(self):
        """Test getting default model configuration."""
        config = get_model_config()
        
        assert isinstance(config, ModelConfig)
        assert isinstance(config.clip, CLIPConfig)
        assert isinstance(config.text_encoder, TextEncoderConfig)
        assert isinstance(config.model_manager, ModelManagerConfig)
        assert isinstance(config.performance, PerformanceConfig)


class TestEnumValues:
    """Test cases for enum values."""
    
    def test_clip_model_variants(self):
        """Test CLIP model variant enum values."""
        assert CLIPModelVariant.VIT_B_32.value == "ViT-B/32"
        assert CLIPModelVariant.VIT_B_16.value == "ViT-B/16"
        assert CLIPModelVariant.VIT_L_14.value == "ViT-L/14"
        assert CLIPModelVariant.RN50.value == "RN50"
    
    def test_text_model_variants(self):
        """Test text model variant enum values."""
        assert TextModelVariant.ALL_MINILM_L6_V2.value == "all-MiniLM-L6-v2"
        assert TextModelVariant.ALL_MPNET_BASE_V2.value == "all-mpnet-base-v2"
        assert TextModelVariant.MULTI_QA_MINILM_L6_COS_V1.value == "multi-qa-MiniLM-L6-cos-v1"
    
    def test_device_types(self):
        """Test device type enum values."""
        assert DeviceType.CUDA.value == "cuda"
        assert DeviceType.CPU.value == "cpu"
        assert DeviceType.MPS.value == "mps"
        assert DeviceType.AUTO.value == "auto"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])