"""Unit tests for CLIP encoder."""

import numpy as np
import pytest
from PIL import Image
from unittest.mock import Mock, patch

from src.models.clip_encoder import CLIPEncoder, CLIPEncodingError
from src.models.config import CLIPConfig, CLIPModelVariant, DeviceType


class TestCLIPEncoder:
    """Test cases for CLIP encoder."""
    
    def test_init_with_default_config(self, mock_all_models):
        """Test CLIP encoder initialization with default configuration."""
        encoder = CLIPEncoder()
        
        assert encoder.config is not None
        assert encoder.device == "cpu"  # Should fallback to CPU in tests
        assert encoder.model is not None
        assert encoder.preprocess is not None
        assert isinstance(encoder._embedding_cache, dict)
        assert len(encoder._embedding_cache) == 0
    
    def test_init_with_custom_config(self, mock_all_models, clip_config):
        """Test CLIP encoder initialization with custom configuration."""
        encoder = CLIPEncoder(clip_config)
        
        assert encoder.config == clip_config
        assert encoder.device == clip_config.actual_device
        assert encoder.config.model_name == CLIPModelVariant.VIT_B_32
        assert encoder.config.batch_size == 2
    
    def test_encode_image_from_path(self, mock_all_models, clip_config, sample_image_file):
        """Test encoding image from file path."""
        encoder = CLIPEncoder(clip_config)
        
        embedding = encoder.encode_image(sample_image_file)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (512,)  # VIT_B_32 embedding dimension
        assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)  # Should be normalized
    
    def test_encode_image_from_pil(self, mock_all_models, clip_config, sample_image):
        """Test encoding PIL image."""
        encoder = CLIPEncoder(clip_config)
        
        embedding = encoder.encode_image(sample_image)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (512,)
        assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)
    
    def test_encode_image_nonexistent_file(self, mock_all_models, clip_config):
        """Test encoding nonexistent image file raises error."""
        with patch('pathlib.Path.exists', return_value=False):
            encoder = CLIPEncoder(clip_config)
            
            with pytest.raises(CLIPEncodingError, match="Image file not found"):
                encoder.encode_image("nonexistent.jpg")
    
    def test_encode_image_invalid_input_type(self, mock_all_models, clip_config):
        """Test encoding invalid input type raises error."""
        encoder = CLIPEncoder(clip_config)
        
        with pytest.raises(CLIPEncodingError, match="Unsupported image input type"):
            encoder.encode_image(123)
    
    def test_encode_text(self, mock_all_models, clip_config):
        """Test encoding text."""
        encoder = CLIPEncoder(clip_config)
        
        embedding = encoder.encode_text("a photo of a cat")
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (512,)
        assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)
    
    def test_encode_text_empty_string(self, mock_all_models, clip_config):
        """Test encoding empty text raises error."""
        encoder = CLIPEncoder(clip_config)
        
        with pytest.raises(CLIPEncodingError, match="Text input cannot be empty"):
            encoder.encode_text("")
        
        with pytest.raises(CLIPEncodingError, match="Text input cannot be empty"):
            encoder.encode_text("   ")
    
    def test_encode_images_batch(self, mock_all_models, clip_config, sample_image_file, sample_image):
        """Test batch image encoding."""
        encoder = CLIPEncoder(clip_config)
        
        images = [sample_image_file, sample_image]
        embeddings = encoder.encode_images_batch(images)
        
        assert len(embeddings) == 2
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (512,)
            assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)
    
    def test_encode_images_batch_empty_list(self, mock_all_models, clip_config):
        """Test batch encoding with empty list."""
        encoder = CLIPEncoder(clip_config)
        
        embeddings = encoder.encode_images_batch([])
        
        assert embeddings == []
    
    def test_encode_texts_batch(self, mock_all_models, clip_config, sample_texts):
        """Test batch text encoding."""
        encoder = CLIPEncoder(clip_config)
        
        embeddings = encoder.encode_texts_batch(sample_texts[:3])
        
        assert len(embeddings) == 3
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (512,)
            assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)
    
    def test_encode_texts_batch_empty_list(self, mock_all_models, clip_config):
        """Test batch text encoding with empty list."""
        encoder = CLIPEncoder(clip_config)
        
        embeddings = encoder.encode_texts_batch([])
        
        assert embeddings == []
    
    def test_calculate_similarity_cosine(self, mock_all_models, clip_config, sample_embeddings):
        """Test cosine similarity calculation."""
        encoder = CLIPEncoder(clip_config)
        
        emb1, emb2 = sample_embeddings[:2]
        similarity = encoder.calculate_similarity(emb1, emb2, method="cosine")
        
        assert isinstance(similarity, (float, np.floating))
        assert 0.0 <= similarity <= 1.0
    
    def test_calculate_similarity_dot_product(self, mock_all_models, clip_config, sample_embeddings):
        """Test dot product similarity calculation."""
        encoder = CLIPEncoder(clip_config)
        
        emb1, emb2 = sample_embeddings[:2]
        similarity = encoder.calculate_similarity(emb1, emb2, method="dot")
        
        assert isinstance(similarity, float)
    
    def test_calculate_similarity_mismatched_shapes(self, mock_all_models, clip_config):
        """Test similarity calculation with mismatched embedding shapes."""
        encoder = CLIPEncoder(clip_config)
        
        emb1 = np.random.randn(512)
        emb2 = np.random.randn(256)
        
        with pytest.raises(CLIPEncodingError, match="Embedding shapes don't match"):
            encoder.calculate_similarity(emb1, emb2)
    
    def test_calculate_similarity_invalid_method(self, mock_all_models, clip_config, sample_embeddings):
        """Test similarity calculation with invalid method."""
        encoder = CLIPEncoder(clip_config)
        
        emb1, emb2 = sample_embeddings[:2]
        
        with pytest.raises(CLIPEncodingError, match="Unsupported similarity method"):
            encoder.calculate_similarity(emb1, emb2, method="invalid")
    
    def test_find_most_similar(self, mock_all_models, clip_config, sample_embeddings):
        """Test finding most similar embeddings."""
        encoder = CLIPEncoder(clip_config)
        
        query = sample_embeddings[0]
        candidates = sample_embeddings[1:]
        
        results = encoder.find_most_similar(query, candidates, top_k=2)
        
        assert len(results) == 2
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, (float, np.floating))
            assert 0 <= idx < len(candidates)
            assert 0.0 <= score <= 1.0
        
        # Results should be sorted by similarity (descending)
        assert results[0][1] >= results[1][1]
    
    def test_find_most_similar_empty_candidates(self, mock_all_models, clip_config, sample_embedding):
        """Test finding similar embeddings with empty candidates."""
        encoder = CLIPEncoder(clip_config)
        
        results = encoder.find_most_similar(sample_embedding, [], top_k=5)
        
        assert results == []
    
    def test_caching_enabled(self, mock_all_models, clip_config, sample_image_file):
        """Test embedding caching functionality."""
        clip_config.cache_embeddings = True
        encoder = CLIPEncoder(clip_config)
        
        # First encoding should miss cache
        embedding1 = encoder.encode_image(sample_image_file)
        stats1 = encoder.get_performance_stats()
        
        # Second encoding should hit cache
        embedding2 = encoder.encode_image(sample_image_file)
        stats2 = encoder.get_performance_stats()
        
        # Embeddings should be identical
        np.testing.assert_array_equal(embedding1, embedding2)
        
        # Cache hit count should increase
        assert stats2["cache_hits"] > stats1["cache_hits"]
    
    def test_caching_disabled(self, mock_all_models, clip_config, sample_image_file):
        """Test behavior when caching is disabled."""
        clip_config.cache_embeddings = False
        encoder = CLIPEncoder(clip_config)
        
        # Encode same image twice
        encoder.encode_image(sample_image_file)
        encoder.encode_image(sample_image_file)
        
        stats = encoder.get_performance_stats()
        assert stats["cache_hits"] == 0
    
    def test_cache_size_limit(self, mock_all_models, clip_config, sample_texts):
        """Test cache size limit enforcement."""
        clip_config.cache_embeddings = True
        clip_config.max_cache_size = 2
        encoder = CLIPEncoder(clip_config)
        
        # Encode more texts than cache limit
        for text in sample_texts[:4]:
            encoder.encode_text(text)
        
        # Cache should not exceed limit
        assert len(encoder._embedding_cache) <= clip_config.max_cache_size
    
    def test_clear_cache(self, mock_all_models, clip_config, sample_texts):
        """Test cache clearing."""
        clip_config.cache_embeddings = True
        encoder = CLIPEncoder(clip_config)
        
        # Fill cache
        for text in sample_texts[:3]:
            encoder.encode_text(text)
        
        assert len(encoder._embedding_cache) > 0
        
        # Clear cache
        encoder.clear_cache()
        
        assert len(encoder._embedding_cache) == 0
    
    def test_get_performance_stats(self, mock_all_models, clip_config, sample_texts, sample_image_file):
        """Test performance statistics collection."""
        encoder = CLIPEncoder(clip_config)
        
        # Process some data
        encoder.encode_image(sample_image_file)
        encoder.encode_text(sample_texts[0])
        
        stats = encoder.get_performance_stats()
        
        assert "images_processed" in stats
        assert "texts_processed" in stats
        assert "total_inference_time" in stats
        assert "cache_hits" in stats
        assert "avg_inference_time" in stats
        assert "cache_hit_rate" in stats
        
        assert stats["images_processed"] == 1
        assert stats["texts_processed"] == 1
        assert stats["total_inference_time"] >= 0
    
    def test_get_embedding_dimension(self, mock_all_models, clip_config):
        """Test getting embedding dimension."""
        encoder = CLIPEncoder(clip_config)
        
        dimension = encoder.get_embedding_dimension()
        
        assert dimension == 512  # VIT_B_32 dimension
        assert dimension == encoder.config.embedding_dimension
    
    def test_model_loading_failure(self, clip_config):
        """Test handling of model loading failure."""
        with patch('src.models.clip_encoder.clip.load', side_effect=Exception("Model loading failed")) as mock_load:
            with pytest.raises(CLIPEncodingError, match="Model loading failed"):
                CLIPEncoder(clip_config)
            # Verify the mock was called
            mock_load.assert_called_once()
    
    def test_encoding_failure_recovery(self, mock_all_models, clip_config, sample_image_file):
        """Test recovery from encoding failures."""
        encoder = CLIPEncoder(clip_config)
        
        # Mock a failure in the model
        with patch.object(encoder.model, 'encode_image', side_effect=Exception("Encoding failed")):
            with pytest.raises(CLIPEncodingError, match="Image encoding failed"):
                encoder.encode_image(sample_image_file)
    
    @pytest.mark.parametrize("model_variant", [
        CLIPModelVariant.VIT_B_32,
        CLIPModelVariant.VIT_B_16,
        CLIPModelVariant.VIT_L_14,
    ])
    def test_different_model_variants(self, mock_all_models, temp_dir, model_variant):
        """Test different CLIP model variants."""
        config = CLIPConfig(
            model_name=model_variant,
            device=DeviceType.CPU,
        )
        
        encoder = CLIPEncoder(config)
        
        assert encoder.config.model_name == model_variant
        assert encoder.get_embedding_dimension() > 0
    
    def test_batch_processing_with_custom_batch_size(self, mock_all_models, clip_config, sample_texts):
        """Test batch processing with custom batch size."""
        encoder = CLIPEncoder(clip_config)
        
        # Use smaller batch size than config default
        embeddings = encoder.encode_texts_batch(sample_texts, batch_size=1)
        
        assert len(embeddings) == len(sample_texts)
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (512,)