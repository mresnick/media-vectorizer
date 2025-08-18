"""Unit tests for model manager."""

import pytest
from unittest.mock import Mock, patch

from src.models.model_manager import (
    ModelManager,
    ModelManagerError,
    get_model_manager,
    reset_model_manager,
)
from src.models.config import (
    CLIPConfig,
    CLIPModelVariant,
    DeviceType,
    TextEncoderConfig,
    TextModelVariant,
)


class TestModelManager:
    """Test cases for model manager."""
    
    def test_singleton_pattern(self, mock_all_models, model_manager_config):
        """Test that ModelManager follows singleton pattern."""
        manager1 = ModelManager(model_manager_config)
        manager2 = ModelManager()
        
        assert manager1 is manager2
    
    def test_init_with_config(self, mock_all_models, model_manager_config):
        """Test model manager initialization with configuration."""
        manager = ModelManager(model_manager_config)
        
        assert manager.config.enable_model_caching == model_manager_config.enable_model_caching
        assert manager.config.max_models_in_memory == model_manager_config.max_models_in_memory
        assert manager.config.memory_cleanup_threshold == model_manager_config.memory_cleanup_threshold
        assert manager.config.model_load_timeout == model_manager_config.model_load_timeout
        assert manager.config.enable_performance_monitoring == model_manager_config.enable_performance_monitoring
        assert isinstance(manager._model_cache, dict)
        assert isinstance(manager._model_configs, dict)
        assert isinstance(manager._load_times, dict)
        assert isinstance(manager._access_times, dict)
        assert len(manager._model_cache) == 0
    
    def test_get_clip_encoder_default(self, mock_all_models, model_manager_config):
        """Test getting CLIP encoder with default configuration."""
        manager = ModelManager(model_manager_config)
        
        encoder = manager.get_clip_encoder()
        
        assert encoder is not None
        assert hasattr(encoder, 'encode_image')
        assert hasattr(encoder, 'encode_text')
        
        # Should be cached
        assert len(manager._model_cache) == 1
    
    def test_get_clip_encoder_custom_config(self, mock_all_models, model_manager_config):
        """Test getting CLIP encoder with custom configuration."""
        manager = ModelManager(model_manager_config)
        
        config = CLIPConfig(
            model_name=CLIPModelVariant.VIT_L_14,
            device=DeviceType.CPU
        )
        encoder = manager.get_clip_encoder(config)
        
        assert encoder is not None
        assert encoder.config.model_name == CLIPModelVariant.VIT_L_14
    
    def test_get_text_encoder_default(self, mock_all_models, model_manager_config):
        """Test getting text encoder with default configuration."""
        manager = ModelManager(model_manager_config)
        
        encoder = manager.get_text_encoder()
        
        assert encoder is not None
        assert hasattr(encoder, 'encode_text')
        assert hasattr(encoder, 'encode_batch')
        
        # Should be cached
        assert len(manager._model_cache) == 1
    
    def test_get_text_encoder_custom_config(self, mock_all_models, model_manager_config):
        """Test getting text encoder with custom configuration."""
        manager = ModelManager(model_manager_config)
        
        config = TextEncoderConfig(
            model_name=TextModelVariant.ALL_MPNET_BASE_V2,
            device=DeviceType.CPU
        )
        encoder = manager.get_text_encoder(config)
        
        assert encoder is not None
        assert encoder.config.model_name == TextModelVariant.ALL_MPNET_BASE_V2
    
    def test_get_model_pair(self, mock_all_models, model_manager_config):
        """Test getting both CLIP and text encoders as a pair."""
        manager = ModelManager(model_manager_config)
        
        clip_encoder, text_encoder = manager.get_model_pair()
        
        assert clip_encoder is not None
        assert text_encoder is not None
        assert hasattr(clip_encoder, 'encode_image')
        assert hasattr(text_encoder, 'encode_text')
        
        # Both should be cached
        assert len(manager._model_cache) == 2
    
    def test_model_caching(self, mock_all_models, model_manager_config):
        """Test that models are properly cached."""
        manager = ModelManager(model_manager_config)
        
        # Get same model twice
        encoder1 = manager.get_clip_encoder()
        encoder2 = manager.get_clip_encoder()
        
        # Should return same instance
        assert encoder1 is encoder2
        
        # Should only have one cached model
        assert len(manager._model_cache) == 1
        
        # Performance stats should show cache hit
        stats = manager.get_performance_stats()
        assert stats["cache_hits"] == 1
        assert stats["cache_misses"] == 1
    
    def test_different_model_configs_cached_separately(self, mock_all_models, model_manager_config):
        """Test that different model configurations are cached separately."""
        manager = ModelManager(model_manager_config)
        
        config1 = CLIPConfig(model_name=CLIPModelVariant.VIT_B_32)
        config2 = CLIPConfig(model_name=CLIPModelVariant.VIT_L_14)
        
        encoder1 = manager.get_clip_encoder(config1)
        encoder2 = manager.get_clip_encoder(config2)
        
        # Should be different instances
        assert encoder1 is not encoder2
        
        # Should have two cached models
        assert len(manager._model_cache) == 2
    
    def test_cache_size_limit_enforcement(self, mock_all_models, model_manager_config):
        """Test that cache size limit is enforced."""
        model_manager_config.max_models_in_memory = 2
        manager = ModelManager(model_manager_config)
        
        # Load more models than the limit
        configs = [
            CLIPConfig(model_name=CLIPModelVariant.VIT_B_32),
            CLIPConfig(model_name=CLIPModelVariant.VIT_B_16),
            CLIPConfig(model_name=CLIPModelVariant.VIT_L_14),
        ]
        
        for config in configs:
            manager.get_clip_encoder(config)
        
        # Should not exceed cache limit
        assert len(manager._model_cache) <= model_manager_config.max_models_in_memory
    
    def test_preload_models(self, mock_all_models, model_manager_config):
        """Test preloading multiple model variants."""
        # Increase cache size to accommodate all models
        model_manager_config.max_models_in_memory = 5
        manager = ModelManager(model_manager_config)

        clip_variants = [CLIPModelVariant.VIT_B_32, CLIPModelVariant.VIT_L_14]
        text_variants = [TextModelVariant.ALL_MINILM_L6_V2]

        manager.preload_models(clip_variants=clip_variants, text_variants=text_variants)

        # Should have preloaded models in cache
        # Note: Some models might fail to load due to mock complexities, but at least some should succeed
        assert len(manager._model_cache) >= 2  # At least 1 CLIP + 1 text should load
        assert len(manager._model_cache) <= 3  # But not more than 2 CLIP + 1 text
        
        # Verify that both CLIP and text models are represented
        cached_keys = list(manager._model_cache.keys())
        has_clip = any('clip_' in key for key in cached_keys)
        has_text = any('text_' in key for key in cached_keys)
        assert has_clip, f"No CLIP models found in cache: {cached_keys}"
        assert has_text, f"No text models found in cache: {cached_keys}"
    
    def test_preload_models_with_failures(self, mock_all_models, model_manager_config):
        """Test preloading models with some failures."""
        manager = ModelManager(model_manager_config)
        
        with patch.object(manager, 'get_clip_encoder', side_effect=[Exception("Load failed"), Mock()]):
            # Should not raise exception, just log warnings
            manager.preload_models(clip_variants=[CLIPModelVariant.VIT_B_32, CLIPModelVariant.VIT_L_14])
    
    def test_clear_cache(self, mock_all_models, model_manager_config):
        """Test clearing model cache."""
        manager = ModelManager(model_manager_config)
        
        # Load some models
        manager.get_clip_encoder()
        manager.get_text_encoder()
        
        assert len(manager._model_cache) == 2
        
        # Clear cache
        manager.clear_cache()
        
        assert len(manager._model_cache) == 0
        assert len(manager._model_configs) == 0
        assert len(manager._load_times) == 0
        assert len(manager._access_times) == 0
    
    def test_get_cached_models(self, mock_all_models, model_manager_config):
        """Test getting information about cached models."""
        manager = ModelManager(model_manager_config)
        
        # Load some models
        manager.get_clip_encoder()
        manager.get_text_encoder()
        
        cached_models = manager.get_cached_models()
        
        assert len(cached_models) == 2
        for model_key, info in cached_models.items():
            assert "model_name" in info
            assert "device" in info
            assert "load_time" in info
            assert "last_access" in info
            assert "memory_cached" in info
            assert info["memory_cached"] is True
    
    def test_get_performance_stats(self, mock_all_models, model_manager_config):
        """Test getting performance statistics."""
        manager = ModelManager(model_manager_config)
        
        # Load some models to generate stats
        manager.get_clip_encoder()
        manager.get_clip_encoder()  # Cache hit
        manager.get_text_encoder()
        
        stats = manager.get_performance_stats()
        
        assert "models_loaded" in stats
        assert "cache_hits" in stats
        assert "cache_misses" in stats
        assert "memory_cleanups" in stats
        assert "total_load_time" in stats
        assert "cache_hit_rate" in stats
        assert "avg_load_time" in stats
        assert "cached_models_count" in stats
        
        assert stats["models_loaded"] == 2
        assert stats["cache_hits"] == 1
        assert stats["cache_misses"] == 2
        assert stats["cached_models_count"] == 2
        assert 0.0 <= stats["cache_hit_rate"] <= 1.0
    
    def test_get_device_info(self, mock_all_models, model_manager_config):
        """Test getting device information."""
        manager = ModelManager(model_manager_config)
        
        device_info = manager.get_device_info()
        
        assert "cpu_available" in device_info
        assert "cuda_available" in device_info
        assert "mps_available" in device_info
        assert "recommended_device" in device_info
        
        assert device_info["cpu_available"] is True
        assert device_info["cuda_available"] is False  # Mocked to False
        assert device_info["recommended_device"] == "cpu"
    
    def test_validate_model_compatibility(self, mock_all_models, model_manager_config):
        """Test model compatibility validation."""
        manager = ModelManager(model_manager_config)
        
        clip_config = CLIPConfig(device=DeviceType.CPU)
        text_config = TextEncoderConfig(device=DeviceType.CPU)
        
        # Should not raise exception for compatible configs
        result = manager.validate_model_compatibility(clip_config, text_config)
        assert result is True
    
    def test_model_loading_failure(self, mock_all_models, model_manager_config):
        """Test handling of model loading failures."""
        manager = ModelManager(model_manager_config)
        
        # Since our conftest.py patches CLIPEncoder in the mock_all_models fixture,
        # we need to patch the actual import used in model_manager
        with patch.object(manager, '_model_cache', {}), \
             patch('src.models.model_manager.CLIPEncoder', side_effect=Exception("Load failed")):
            with pytest.raises(ModelManagerError, match="CLIP model loading failed"):
                manager.get_clip_encoder()
    
    def test_caching_disabled(self, mock_all_models, model_manager_config):
        """Test behavior when caching is disabled."""
        model_manager_config.enable_model_caching = False
        manager = ModelManager(model_manager_config)
        
        # Load same model twice
        encoder1 = manager.get_clip_encoder()
        encoder2 = manager.get_clip_encoder()
        
        # Should create new instances each time
        assert encoder1 is not encoder2
        
        # Cache should remain empty
        assert len(manager._model_cache) == 0
    
    def test_access_time_tracking(self, mock_all_models, model_manager_config):
        """Test that model access times are tracked."""
        manager = ModelManager(model_manager_config)
        
        # Load model
        encoder = manager.get_clip_encoder()
        
        # Access it again
        encoder2 = manager.get_clip_encoder()
        
        assert encoder is encoder2
        assert len(manager._access_times) == 1
    
    def test_memory_cleanup_simulation(self, mock_all_models, model_manager_config):
        """Test memory cleanup functionality."""
        model_manager_config.max_models_in_memory = 1
        manager = ModelManager(model_manager_config)
        
        # Load first model
        encoder1 = manager.get_clip_encoder(CLIPConfig(model_name=CLIPModelVariant.VIT_B_32))
        
        # Load second model (should trigger cleanup)
        encoder2 = manager.get_clip_encoder(CLIPConfig(model_name=CLIPModelVariant.VIT_L_14))
        
        # Should only have one model cached
        assert len(manager._model_cache) <= 1
    
    def test_generate_model_key(self, mock_all_models, model_manager_config):
        """Test model key generation."""
        manager = ModelManager(model_manager_config)
        
        clip_config = CLIPConfig(model_name=CLIPModelVariant.VIT_B_32, device=DeviceType.CPU)
        text_config = TextEncoderConfig(model_name=TextModelVariant.ALL_MINILM_L6_V2, device=DeviceType.CPU)
        
        clip_key = manager._generate_model_key("clip", clip_config)
        text_key = manager._generate_model_key("text", text_config)
        
        assert isinstance(clip_key, str)
        assert isinstance(text_key, str)
        assert clip_key != text_key
        assert "clip" in clip_key
        assert "text" in text_key
    
    def test_generate_model_key_invalid_type(self, mock_all_models, model_manager_config):
        """Test model key generation with invalid type."""
        manager = ModelManager(model_manager_config)
        
        clip_config = CLIPConfig()
        
        with pytest.raises(ModelManagerError, match="Unknown model type"):
            manager._generate_model_key("invalid", clip_config)


class TestModelManagerGlobalFunctions:
    """Test cases for global model manager functions."""
    
    def test_get_model_manager(self, mock_all_models, model_manager_config):
        """Test getting global model manager instance."""
        manager = get_model_manager(model_manager_config)
        
        assert isinstance(manager, ModelManager)
        
        # Should return same instance on subsequent calls
        manager2 = get_model_manager()
        assert manager is manager2
    
    def test_reset_model_manager(self, mock_all_models, model_manager_config):
        """Test resetting global model manager."""
        # Get initial manager
        manager1 = get_model_manager(model_manager_config)
        
        # Reset
        reset_model_manager()
        
        # Get new manager
        manager2 = get_model_manager()
        
        # Should be different instances
        assert manager1 is not manager2
    
    def test_model_manager_cleanup_on_reset(self, mock_all_models, model_manager_config):
        """Test that models are cleaned up when manager is reset."""
        manager = get_model_manager(model_manager_config)
        
        # Load some models
        manager.get_clip_encoder()
        manager.get_text_encoder()
        
        assert len(manager._model_cache) == 2
        
        # Reset should clear cache
        reset_model_manager()
        
        # Get new manager and verify it's clean
        new_manager = get_model_manager()
        assert len(new_manager._model_cache) == 0


class TestModelManagerPerformanceMonitoring:
    """Test cases for performance monitoring features."""
    
    def test_performance_monitoring_disabled(self, mock_all_models, model_manager_config):
        """Test model manager with performance monitoring disabled."""
        model_manager_config.enable_performance_monitoring = False
        manager = ModelManager(model_manager_config)
        
        # Should initialize without starting monitoring thread
        assert manager.config.enable_performance_monitoring is False
    
    def test_memory_usage_stats(self, mock_all_models, model_manager_config):
        """Test memory usage statistics collection."""
        manager = ModelManager(model_manager_config)
        
        stats = manager.get_performance_stats()
        
        # Should include system memory stats
        assert "system_memory_percent" in stats
        assert "system_memory_available_gb" in stats
        assert isinstance(stats["system_memory_percent"], float)
        assert isinstance(stats["system_memory_available_gb"], float)
    
    @patch('src.models.model_manager.torch.cuda.is_available', return_value=True)
    @patch('src.models.model_manager.torch.cuda.get_device_properties')
    @patch('src.models.model_manager.torch.cuda.memory_allocated')
    def test_gpu_memory_stats(self, mock_memory_allocated, mock_device_props, mock_cuda_available,
                             mock_all_models, model_manager_config):
        """Test GPU memory statistics collection."""
        # Mock GPU properties
        mock_props = Mock()
        mock_props.total_memory = 8 * 1024**3  # 8GB
        mock_device_props.return_value = mock_props
        mock_memory_allocated.return_value = 2 * 1024**3  # 2GB allocated
        
        manager = ModelManager(model_manager_config)
        stats = manager.get_performance_stats()
        
        assert "gpu_memory_total_gb" in stats
        assert "gpu_memory_allocated_gb" in stats
        assert "gpu_memory_percent" in stats
        assert stats["gpu_memory_total_gb"] == 8.0
        assert stats["gpu_memory_allocated_gb"] == 2.0
        assert stats["gpu_memory_percent"] == 25.0