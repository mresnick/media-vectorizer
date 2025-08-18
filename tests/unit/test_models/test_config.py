"""Unit tests for model configuration."""

import pytest
from pathlib import Path
from unittest.mock import patch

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


class TestDeviceManager:
    """Test cases for device manager."""
    
    @patch('src.models.config.torch.cuda.is_available', return_value=True)
    @patch('src.models.config.torch.cuda.device_count', return_value=2)
    @patch('torch.cuda.is_available', return_value=True)
    @patch('torch.cuda.device_count', return_value=2)
    def test_get_available_device_cuda_available(self, mock_device_count, mock_cuda_available, mock_src_device_count, mock_src_cuda_available):
        """Test device selection when CUDA is available."""
        device = DeviceManager.get_available_device(DeviceType.AUTO)
        assert device == "cuda"
        
        device = DeviceManager.get_available_device(DeviceType.CUDA)
        assert device == "cuda"
    
    @patch('src.models.config.torch.cuda.is_available', return_value=False)
    @patch('torch.cuda.is_available', return_value=False)
    def test_get_available_device_cuda_not_available(self, mock_cuda_available, mock_cuda_available2):
        """Test device selection when CUDA is not available."""
        device = DeviceManager.get_available_device(DeviceType.AUTO)
        assert device == "cpu"
        
        device = DeviceManager.get_available_device(DeviceType.CUDA)
        assert device == "cpu"  # Should fallback to CPU
    
    @patch('src.models.config.torch.cuda.is_available', return_value=False)
    @patch('torch.cuda.is_available', return_value=False)
    @patch('src.models.config.torch.backends.mps.is_available', return_value=True)
    @patch('torch.backends.mps.is_available', return_value=True)
    def test_get_available_device_mps_available(self, mock_mps_available, mock_mps_available2, mock_cuda_available, mock_cuda_available2):
        """Test device selection when MPS is available."""
        device = DeviceManager.get_available_device(DeviceType.AUTO)
        assert device == "mps"
        
        device = DeviceManager.get_available_device(DeviceType.MPS)
        assert device == "mps"
    
    def test_get_available_device_cpu_explicit(self):
        """Test explicit CPU device selection."""
        device = DeviceManager.get_available_device(DeviceType.CPU)
        assert device == "cpu"
    
    @patch('src.models.config.torch.cuda.is_available', return_value=True)
    @patch('torch.cuda.is_available', return_value=True)
    @patch('src.models.config.torch.cuda.get_device_properties')
    @patch('src.models.config.torch.cuda.memory_allocated')
    @patch('src.models.config.torch.cuda.memory_reserved')
    def test_get_device_memory_info_cuda(self, mock_memory_reserved, mock_memory_allocated,
                                        mock_device_props, mock_cuda_available, mock_cuda_available2):
        """Test getting CUDA device memory information."""
        # Mock device properties
        mock_props = type('MockProps', (), {})()
        mock_props.total_memory = 8 * 1024**3  # 8GB
        mock_device_props.return_value = mock_props
        
        mock_memory_allocated.return_value = 2 * 1024**3  # 2GB
        mock_memory_reserved.return_value = 3 * 1024**3   # 3GB
        
        memory_info = DeviceManager.get_device_memory_info("cuda")
        
        assert memory_info["total_memory"] == 8 * 1024**3
        assert memory_info["allocated_memory"] == 2 * 1024**3
        assert memory_info["cached_memory"] == 3 * 1024**3
    
    def test_get_device_memory_info_cpu(self):
        """Test getting CPU device memory information."""
        memory_info = DeviceManager.get_device_memory_info("cpu")
        
        assert memory_info["total_memory"] == 0
        assert memory_info["allocated_memory"] == 0
        assert memory_info["cached_memory"] == 0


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
        assert config.actual_device == "cpu"
    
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
        assert config.actual_device == "cpu"
    
    def test_invalid_batch_size(self):
        """Test validation of invalid batch size."""
        with pytest.raises(ValueError):
            TextEncoderConfig(batch_size=0)
        
        with pytest.raises(ValueError):
            TextEncoderConfig(batch_size=600)  # Above maximum
    
    def test_invalid_sequence_length(self):
        """Test validation of invalid sequence length."""
        with pytest.raises(ValueError):
            TextEncoderConfig(max_sequence_length=0)
        
        with pytest.raises(ValueError):
            TextEncoderConfig(max_sequence_length=3000)  # Above maximum


class TestModelManagerConfig:
    """Test cases for model manager configuration."""
    
    def test_default_config(self, temp_dir):
        """Test model manager configuration with default values."""
        config = ModelManagerConfig()
        
        assert isinstance(config.cache_dir, Path)
        assert config.enable_model_caching is True
        assert config.max_models_in_memory == 3
        assert config.memory_cleanup_threshold == 0.8
        assert config.model_load_timeout == 300
        assert config.enable_performance_monitoring is True
    
    def test_custom_config(self, temp_dir):
        """Test model manager configuration with custom values."""
        config = ModelManagerConfig(
            cache_dir=temp_dir / "custom_cache",
            enable_model_caching=False,
            max_models_in_memory=5,
            memory_cleanup_threshold=0.9,
            model_load_timeout=600,
            enable_performance_monitoring=False
        )
        
        assert config.cache_dir == temp_dir / "custom_cache"
        assert config.enable_model_caching is False
        assert config.max_models_in_memory == 5
        assert config.memory_cleanup_threshold == 0.9
        assert config.model_load_timeout == 600
        assert config.enable_performance_monitoring is False
    
    def test_cache_dir_creation(self, temp_dir):
        """Test that cache directory is created if it doesn't exist."""
        cache_dir = temp_dir / "new_cache_dir"
        assert not cache_dir.exists()
        
        config = ModelManagerConfig(cache_dir=cache_dir)
        
        assert cache_dir.exists()
        assert config.cache_dir == cache_dir
    
    def test_invalid_max_models(self):
        """Test validation of invalid max models."""
        with pytest.raises(ValueError):
            ModelManagerConfig(max_models_in_memory=0)
        
        with pytest.raises(ValueError):
            ModelManagerConfig(max_models_in_memory=15)  # Above maximum
    
    def test_invalid_memory_threshold(self):
        """Test validation of invalid memory threshold."""
        with pytest.raises(ValueError):
            ModelManagerConfig(memory_cleanup_threshold=0.05)  # Below minimum
        
        with pytest.raises(ValueError):
            ModelManagerConfig(memory_cleanup_threshold=1.0)  # Above maximum
    
    def test_invalid_timeout(self):
        """Test validation of invalid timeout."""
        with pytest.raises(ValueError):
            ModelManagerConfig(model_load_timeout=20)  # Below minimum
        
        with pytest.raises(ValueError):
            ModelManagerConfig(model_load_timeout=2000)  # Above maximum


class TestPerformanceConfig:
    """Test cases for performance configuration."""
    
    def test_default_config(self):
        """Test performance configuration with default values."""
        config = PerformanceConfig()
        
        assert config.enable_mixed_precision is True
        assert config.enable_torch_compile is False
        assert config.num_threads is None
        assert config.enable_memory_efficient_attention is True
        assert config.gradient_checkpointing is False
    
    def test_custom_config(self):
        """Test performance configuration with custom values."""
        config = PerformanceConfig(
            enable_mixed_precision=False,
            enable_torch_compile=True,
            num_threads=8,
            enable_memory_efficient_attention=False,
            gradient_checkpointing=True
        )
        
        assert config.enable_mixed_precision is False
        assert config.enable_torch_compile is True
        assert config.num_threads == 8
        assert config.enable_memory_efficient_attention is False
        assert config.gradient_checkpointing is True
    
    def test_invalid_num_threads(self):
        """Test validation of invalid number of threads."""
        with pytest.raises(ValueError):
            PerformanceConfig(num_threads=0)
    
    @patch('torch.get_num_threads', return_value=4)
    def test_num_threads_warning(self, mock_get_threads):
        """Test warning when requesting more threads than available."""
        # This should not raise an error, just log a warning
        config = PerformanceConfig(num_threads=8)
        assert config.num_threads == 8


class TestModelConfig:
    """Test cases for main model configuration."""
    
    def test_default_config(self):
        """Test model configuration with default values."""
        config = ModelConfig()
        
        assert isinstance(config.clip, CLIPConfig)
        assert isinstance(config.text_encoder, TextEncoderConfig)
        assert isinstance(config.model_manager, ModelManagerConfig)
        assert isinstance(config.performance, PerformanceConfig)
    
    def test_custom_config(self, temp_dir):
        """Test model configuration with custom sub-configurations."""
        clip_config = CLIPConfig(model_name=CLIPModelVariant.VIT_L_14)
        text_config = TextEncoderConfig(model_name=TextModelVariant.ALL_MPNET_BASE_V2)
        manager_config = ModelManagerConfig(cache_dir=temp_dir)
        perf_config = PerformanceConfig(enable_mixed_precision=False)
        
        config = ModelConfig(
            clip=clip_config,
            text_encoder=text_config,
            model_manager=manager_config,
            performance=perf_config
        )
        
        assert config.clip == clip_config
        assert config.text_encoder == text_config
        assert config.model_manager == manager_config
        assert config.performance == perf_config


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
    
    @patch('src.models.config.DeviceManager.get_available_device', return_value="cpu")
    def test_validate_model_compatibility_success(self, mock_get_device):
        """Test successful model compatibility validation."""
        clip_config = CLIPConfig(device=DeviceType.CPU)
        text_config = TextEncoderConfig(device=DeviceType.CPU)
        
        result = validate_model_compatibility(clip_config, text_config)
        assert result is True
    
    @patch('src.models.config.DeviceManager.get_available_device', return_value="cpu")
    def test_validate_model_compatibility_different_devices(self, mock_get_device):
        """Test model compatibility validation with different devices."""
        clip_config = CLIPConfig(device=DeviceType.CPU)
        text_config = TextEncoderConfig(device=DeviceType.CUDA)
        
        # Should still return True but log a warning
        result = validate_model_compatibility(clip_config, text_config)
        assert result is True
    
    @patch('src.models.config.DeviceManager.get_available_device', return_value="cuda")
    @patch('src.models.config.DeviceManager.get_device_memory_info')
    def test_validate_model_compatibility_insufficient_memory(self, mock_memory_info, mock_get_device):
        """Test model compatibility validation with insufficient GPU memory."""
        # Mock insufficient GPU memory
        mock_memory_info.return_value = {
            "total_memory": 2 * 1024**3,  # 2GB total
            "allocated_memory": 0,
            "cached_memory": 0,
        }
        
        clip_config = CLIPConfig(
            model_name=CLIPModelVariant.VIT_L_14,  # Large model
            device=DeviceType.CUDA
        )
        text_config = TextEncoderConfig(
            model_name=TextModelVariant.ALL_MPNET_BASE_V2,  # Large model
            device=DeviceType.CUDA
        )
        
        with pytest.raises(ValueError, match="Insufficient GPU memory"):
            validate_model_compatibility(clip_config, text_config)


class TestConfigValidation:
    """Test cases for configuration validation."""
    
    def test_clip_config_validation(self):
        """Test CLIP configuration validation."""
        # Valid configuration should not raise
        config = CLIPConfig(
            model_name=CLIPModelVariant.VIT_B_32,
            batch_size=32,
            image_size=(224, 224)
        )
        assert config.model_name == CLIPModelVariant.VIT_B_32
    
    def test_text_config_validation(self):
        """Test text encoder configuration validation."""
        # Valid configuration should not raise
        config = TextEncoderConfig(
            model_name=TextModelVariant.ALL_MINILM_L6_V2,
            batch_size=64,
            max_sequence_length=512
        )
        assert config.model_name == TextModelVariant.ALL_MINILM_L6_V2
    
    def test_model_manager_config_validation(self, temp_dir):
        """Test model manager configuration validation."""
        # Valid configuration should not raise
        config = ModelManagerConfig(
            cache_dir=temp_dir,
            max_models_in_memory=3,
            memory_cleanup_threshold=0.8
        )
        assert config.max_models_in_memory == 3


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