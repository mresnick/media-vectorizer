"""Unit tests for text encoder."""

import numpy as np
import pytest
from unittest.mock import Mock, patch

from src.models.text_encoder import TextEncoder, TextEncodingError, TextPreprocessor
from src.models.config import TextEncoderConfig, TextModelVariant, DeviceType


class TestTextPreprocessor:
    """Test cases for text preprocessor."""
    
    def test_clean_text_basic(self):
        """Test basic text cleaning."""
        preprocessor = TextPreprocessor()
        
        text = "  Hello   world!  "
        cleaned = preprocessor.clean_text(text)
        
        assert cleaned == "Hello world!"
    
    def test_clean_text_special_characters(self):
        """Test cleaning special characters."""
        preprocessor = TextPreprocessor()
        
        text = "Hello @#$% world! How are you?"
        cleaned = preprocessor.clean_text(text)
        
        assert cleaned == "Hello  world! How are you?"
    
    def test_clean_text_empty(self):
        """Test cleaning empty text."""
        preprocessor = TextPreprocessor()
        
        assert preprocessor.clean_text("") == ""
        assert preprocessor.clean_text("   ") == ""
        assert preprocessor.clean_text(None) == ""
    
    def test_split_long_text_short(self):
        """Test splitting text that's already short enough."""
        preprocessor = TextPreprocessor()
        
        text = "This is a short text."
        chunks = preprocessor.split_long_text(text, max_length=100)
        
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_split_long_text_sentence_boundary(self):
        """Test splitting long text at sentence boundaries."""
        preprocessor = TextPreprocessor()
        
        text = "This is the first sentence. This is the second sentence. This is the third sentence."
        chunks = preprocessor.split_long_text(text, max_length=50, overlap=10)
        
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 50 or chunk.endswith('.')
    
    def test_split_long_text_word_boundary(self):
        """Test splitting long text at word boundaries when no sentence boundary."""
        preprocessor = TextPreprocessor()
        
        text = "word " * 100  # Long text without sentence endings
        chunks = preprocessor.split_long_text(text, max_length=50, overlap=5)
        
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 50 or chunk.endswith(' ')


class TestTextEncoder:
    """Test cases for text encoder."""
    
    def test_init_with_default_config(self, mock_all_models):
        """Test text encoder initialization with default configuration."""
        encoder = TextEncoder()
        
        assert encoder.config is not None
        assert encoder.device == "cpu"  # Should fallback to CPU in tests
        assert encoder.model is not None
        assert isinstance(encoder.preprocessor, TextPreprocessor)
        assert isinstance(encoder._embedding_cache, dict)
        assert len(encoder._embedding_cache) == 0
    
    def test_init_with_custom_config(self, mock_all_models, text_config):
        """Test text encoder initialization with custom configuration."""
        encoder = TextEncoder(text_config)
        
        assert encoder.config == text_config
        assert encoder.device == text_config.actual_device
        assert encoder.config.model_name == TextModelVariant.ALL_MINILM_L6_V2
        assert encoder.config.batch_size == 2
    
    def test_encode_text_basic(self, mock_all_models, text_config):
        """Test basic text encoding."""
        encoder = TextEncoder(text_config)
        
        embedding = encoder.encode_text("Hello world")
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)  # ALL_MINILM_L6_V2 embedding dimension
        assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)  # Should be normalized
    
    def test_encode_text_empty_string(self, mock_all_models, text_config):
        """Test encoding empty text raises error."""
        encoder = TextEncoder(text_config)
        
        with pytest.raises(TextEncodingError, match="Text input cannot be empty"):
            encoder.encode_text("")
        
        with pytest.raises(TextEncodingError, match="Text input cannot be empty"):
            encoder.encode_text("   ")
    
    def test_encode_text_without_preprocessing(self, mock_all_models, text_config):
        """Test encoding text without preprocessing."""
        encoder = TextEncoder(text_config)
        
        text = "  Hello   world!  "
        embedding = encoder.encode_text(text, preprocess=False)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)
    
    def test_encode_text_long_text_splitting(self, text_config):
        """Test encoding long text that gets split into chunks."""
        text_config.max_sequence_length = 50
        
        # Create a mock TextEncoder that bypasses model loading
        with patch('src.models.text_encoder.TextEncoder._load_model'):
            encoder = TextEncoder(text_config)
            
            # Mock the model's encode method
            mock_model = Mock()
            mock_model.encode.return_value = np.random.rand(384).astype(np.float32)
            encoder.model = mock_model
            
            # Create a long text
            long_text = "This is a very long sentence. " * 10
            embedding = encoder.encode_text(long_text)
            
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (384,)
            assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)

    
    def test_encode_batch_basic(self, mock_all_models, text_config, sample_texts):
        """Test batch text encoding."""
        encoder = TextEncoder(text_config)
        
        embeddings = encoder.encode_batch(sample_texts[:3])
        
        assert len(embeddings) == 3
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (384,)
            assert np.allclose(np.linalg.norm(embedding), 1.0, atol=1e-6)
    
    def test_encode_batch_empty_list(self, mock_all_models, text_config):
        """Test batch encoding with empty list."""
        encoder = TextEncoder(text_config)
        
        embeddings = encoder.encode_batch([])
        
        assert embeddings == []
    
    def test_encode_batch_without_preprocessing(self, mock_all_models, text_config, sample_texts):
        """Test batch encoding without preprocessing."""
        encoder = TextEncoder(text_config)
        
        embeddings = encoder.encode_batch(sample_texts[:2], preprocess=False)
        
        assert len(embeddings) == 2
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (384,)
    
    def test_encode_batch_with_custom_batch_size(self, mock_all_models, text_config, sample_texts):
        """Test batch encoding with custom batch size."""
        encoder = TextEncoder(text_config)
        
        embeddings = encoder.encode_batch(sample_texts, batch_size=1)
        
        assert len(embeddings) == len(sample_texts)
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (384,)
    
    def test_calculate_similarity_cosine(self, mock_all_models, text_config, sample_texts):
        """Test cosine similarity calculation."""
        encoder = TextEncoder(text_config)
        
        emb1 = encoder.encode_text(sample_texts[0])
        emb2 = encoder.encode_text(sample_texts[1])
        
        similarity = encoder.calculate_similarity(emb1, emb2, method="cosine")
        
        assert isinstance(similarity, float)
        assert 0.0 <= similarity <= 1.0
    
    def test_calculate_similarity_dot_product(self, mock_all_models, text_config, sample_texts):
        """Test dot product similarity calculation."""
        encoder = TextEncoder(text_config)
        
        emb1 = encoder.encode_text(sample_texts[0])
        emb2 = encoder.encode_text(sample_texts[1])
        
        similarity = encoder.calculate_similarity(emb1, emb2, method="dot")
        
        assert isinstance(similarity, float)
    
    def test_calculate_similarity_mismatched_shapes(self, mock_all_models, text_config):
        """Test similarity calculation with mismatched embedding shapes."""
        encoder = TextEncoder(text_config)
        
        emb1 = np.random.randn(384)
        emb2 = np.random.randn(512)
        
        with pytest.raises(TextEncodingError, match="Embedding shapes don't match"):
            encoder.calculate_similarity(emb1, emb2)
    
    def test_calculate_similarity_invalid_method(self, mock_all_models, text_config, sample_texts):
        """Test similarity calculation with invalid method."""
        encoder = TextEncoder(text_config)
        
        emb1 = encoder.encode_text(sample_texts[0])
        emb2 = encoder.encode_text(sample_texts[1])
        
        with pytest.raises(TextEncodingError, match="Unsupported similarity method"):
            encoder.calculate_similarity(emb1, emb2, method="invalid")
    
    def test_find_most_similar(self, mock_all_models, text_config, sample_texts):
        """Test finding most similar embeddings."""
        encoder = TextEncoder(text_config)
        
        query_embedding = encoder.encode_text(sample_texts[0])
        candidate_embeddings = encoder.encode_batch(sample_texts[1:])
        
        results = encoder.find_most_similar(query_embedding, candidate_embeddings, top_k=2)
        
        assert len(results) == 2
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, float)
            assert 0 <= idx < len(candidate_embeddings)
            assert 0.0 <= score <= 1.0
        
        # Results should be sorted by similarity (descending)
        assert results[0][1] >= results[1][1]
    
    def test_find_most_similar_empty_candidates(self, mock_all_models, text_config, sample_texts):
        """Test finding similar embeddings with empty candidates."""
        encoder = TextEncoder(text_config)
        
        query_embedding = encoder.encode_text(sample_texts[0])
        results = encoder.find_most_similar(query_embedding, [], top_k=5)
        
        assert results == []
    
    def test_semantic_search(self, mock_all_models, text_config, sample_texts):
        """Test semantic search functionality."""
        encoder = TextEncoder(text_config)
        
        query = "animal"
        corpus = sample_texts[:3]
        
        results = encoder.semantic_search(query, corpus, top_k=2)
        
        assert len(results) <= 2
        for result in results:
            assert "index" in result
            assert "text" in result
            assert "score" in result
            assert isinstance(result["index"], int)
            assert isinstance(result["text"], str)
            assert isinstance(result["score"], float)
            assert 0 <= result["index"] < len(corpus)
            assert result["text"] in corpus
            assert 0.0 <= result["score"] <= 1.0
    
    def test_semantic_search_empty_corpus(self, mock_all_models, text_config):
        """Test semantic search with empty corpus."""
        encoder = TextEncoder(text_config)
        
        results = encoder.semantic_search("query", [], top_k=5)
        
        assert results == []
    
    def test_caching_enabled(self, mock_all_models, text_config, sample_texts):
        """Test embedding caching functionality."""
        text_config.cache_embeddings = True
        encoder = TextEncoder(text_config)
        
        text = sample_texts[0]
        
        # First encoding should miss cache
        embedding1 = encoder.encode_text(text)
        stats1 = encoder.get_performance_stats()
        
        # Second encoding should hit cache
        embedding2 = encoder.encode_text(text)
        stats2 = encoder.get_performance_stats()
        
        # Embeddings should be identical
        np.testing.assert_array_equal(embedding1, embedding2)
        
        # Cache hit count should increase
        assert stats2["cache_hits"] > stats1["cache_hits"]
    
    def test_caching_disabled(self, mock_all_models, text_config, sample_texts):
        """Test behavior when caching is disabled."""
        text_config.cache_embeddings = False
        encoder = TextEncoder(text_config)
        
        text = sample_texts[0]
        
        # Encode same text twice
        encoder.encode_text(text)
        encoder.encode_text(text)
        
        stats = encoder.get_performance_stats()
        assert stats["cache_hits"] == 0
    
    def test_cache_size_limit(self, mock_all_models, text_config, sample_texts):
        """Test cache size limit enforcement."""
        text_config.cache_embeddings = True
        text_config.max_cache_size = 2
        encoder = TextEncoder(text_config)
        
        # Encode more texts than cache limit
        for text in sample_texts:
            encoder.encode_text(text)
        
        # Cache should not exceed limit
        assert len(encoder._embedding_cache) <= text_config.max_cache_size
    
    def test_clear_cache(self, mock_all_models, text_config, sample_texts):
        """Test cache clearing."""
        text_config.cache_embeddings = True
        encoder = TextEncoder(text_config)
        
        # Fill cache
        for text in sample_texts[:3]:
            encoder.encode_text(text)
        
        assert len(encoder._embedding_cache) > 0
        
        # Clear cache
        encoder.clear_cache()
        
        assert len(encoder._embedding_cache) == 0
    
    def test_get_performance_stats(self, mock_all_models, text_config, sample_texts):
        """Test performance statistics collection."""
        encoder = TextEncoder(text_config)
        
        # Process some data
        encoder.encode_text(sample_texts[0])
        encoder.encode_batch(sample_texts[1:3])
        
        stats = encoder.get_performance_stats()
        
        assert "texts_processed" in stats
        assert "total_inference_time" in stats
        assert "cache_hits" in stats
        assert "preprocessing_time" in stats
        assert "avg_inference_time" in stats
        assert "avg_preprocessing_time" in stats
        assert "cache_hit_rate" in stats
        
        assert stats["texts_processed"] >= 3
        assert stats["total_inference_time"] >= 0
        assert stats["preprocessing_time"] >= 0
    
    def test_get_embedding_dimension(self, mock_all_models, text_config):
        """Test getting embedding dimension."""
        encoder = TextEncoder(text_config)
        
        dimension = encoder.get_embedding_dimension()
        
        assert dimension == 384  # ALL_MINILM_L6_V2 dimension
        assert dimension == encoder.config.embedding_dimension
    
    def test_model_loading_failure(self, text_config):
        """Test handling of model loading failure."""
        # Since our conftest.py mocks sentence_transformers globally, we need to patch the actual import
        # in the text_encoder module
        with patch('src.models.text_encoder.SentenceTransformer', side_effect=Exception("Model loading failed")):
            with pytest.raises(TextEncodingError, match="Model loading failed"):
                TextEncoder(text_config)
    
    def test_encoding_failure_recovery(self, mock_all_models, text_config, sample_texts):
        """Test recovery from encoding failures."""
        encoder = TextEncoder(text_config)
        
        # Mock a failure in the model
        with patch.object(encoder.model, 'encode', side_effect=Exception("Encoding failed")):
            with pytest.raises(TextEncodingError, match="Text encoding failed"):
                encoder.encode_text(sample_texts[0])
    
    def test_batch_encoding_with_mixed_cache_hits(self, mock_all_models, text_config, sample_texts):
        """Test batch encoding with some texts cached and some not."""
        text_config.cache_embeddings = True
        encoder = TextEncoder(text_config)
        
        # Pre-cache some texts
        encoder.encode_text(sample_texts[0])
        encoder.encode_text(sample_texts[2])
        
        # Batch encode including cached and uncached texts
        embeddings = encoder.encode_batch(sample_texts[:4])
        
        assert len(embeddings) == 4
        for embedding in embeddings:
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (384,)
    
    @pytest.mark.parametrize("model_variant", [
        TextModelVariant.ALL_MINILM_L6_V2,
        TextModelVariant.ALL_MPNET_BASE_V2,
        TextModelVariant.MULTI_QA_MINILM_L6_COS_V1,
    ])
    def test_different_model_variants(self, mock_all_models, temp_dir, model_variant):
        """Test different text model variants."""
        config = TextEncoderConfig(
            model_name=model_variant,
            device=DeviceType.CPU,
        )
        
        encoder = TextEncoder(config)
        
        assert encoder.config.model_name == model_variant
        assert encoder.get_embedding_dimension() > 0
    
    def test_preprocessing_performance_tracking(self, mock_all_models, text_config, sample_texts):
        """Test that preprocessing time is tracked."""
        encoder = TextEncoder(text_config)
        
        # Encode with preprocessing
        encoder.encode_text(sample_texts[0], preprocess=True)
        
        stats = encoder.get_performance_stats()
        assert stats["preprocessing_time"] > 0
        assert stats["avg_preprocessing_time"] > 0
    
    def test_batch_encoding_progress_logging(self, mock_all_models, text_config, sample_texts):
        """Test batch encoding with progress logging."""
        encoder = TextEncoder(text_config)
        
        # This should not raise any errors
        embeddings = encoder.encode_batch(sample_texts, show_progress=True)
        
        assert len(embeddings) == len(sample_texts)