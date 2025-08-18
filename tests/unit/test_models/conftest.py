"""Test fixtures for model unit tests."""

# Mock AI libraries IMMEDIATELY to prevent slow loading - this must be first!
import sys
from unittest.mock import Mock

# Mock the problematic imports before ANY other imports
sys.modules['clip'] = Mock()
sys.modules['sentence_transformers'] = Mock()

# Create a proper torch mock that supports context managers
class MockTorchModule:
    """Mock torch module that supports the context manager protocol."""
    
    class MockNoGradContext:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass
    
    class MockTensor:
        """Mock Tensor class for type hints."""
        pass
    
    def __init__(self):
        self.no_grad = Mock(return_value=self.MockNoGradContext())
        self.cuda = Mock()
        self.cuda.is_available = Mock(return_value=False)
        self.cuda.device_count = Mock(return_value=0)
        self.cuda.empty_cache = Mock()
        self.backends = Mock()
        self.backends.mps = Mock()
        self.backends.mps.is_available = Mock(return_value=False)
        self.is_grad_enabled = Mock(return_value=True)
        self._C = Mock()
        self._C._set_grad_enabled = Mock()
        # Add Tensor for imports
        self.Tensor = self.MockTensor

sys.modules['torch'] = MockTorchModule()

import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Create a proper PIL Image mock class for isinstance checks
class MockPILImage:
    """Mock PIL Image class that works with isinstance checks."""
    def __init__(self, mode='RGB', size=(224, 224)):
        self.mode = mode
        self.size = size
    
    def convert(self, mode):
        return MockPILImage(mode, self.size)
    
    def save(self, *args, **kwargs):
        pass

# Create a comprehensive PIL mock that handles all import patterns
class MockPIL:
    def __init__(self):
        self.Image = MockPILImageModule()
    
class MockPILImageModule:
    def __init__(self):
        self.Image = MockPILImage
    
    def open(self, *args, **kwargs):
        return MockPILImage('RGB', (224, 224))

# Replace PIL modules before any imports
mock_pil = MockPIL()
sys.modules['PIL'] = mock_pil
sys.modules['PIL.Image'] = mock_pil.Image

from src.models.config import (
    CLIPConfig,
    CLIPModelVariant,
    DeviceType,
    ModelManagerConfig,
    TextEncoderConfig,
    TextModelVariant,
)


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def sample_image():
    """Create a sample PIL image for testing."""
    return MockPILImage('RGB', (224, 224))


@pytest.fixture
def sample_image_file(temp_dir: Path) -> Path:
    """Create a sample image file for testing."""
    image_path = temp_dir / "test_image.jpg"
    # Create a dummy image file with actual bytes
    # This bypasses PIL Image since we're mocking it anyway
    with open(image_path, 'wb') as f:
        # Write minimal JPEG header to make it look like a real image
        f.write(b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.\' \",#\x1c\x1c(7),01444\x1f\'9=82<.342\xff\xd9')
    return image_path


@pytest.fixture
def sample_texts() -> list:
    """Sample texts for testing."""
    return [
        "A cat sitting on a mat",
        "A dog running in the park",
        "A bird flying in the sky",
        "Hello world",
        "This is a test sentence",
    ]


@pytest.fixture
def sample_embedding() -> np.ndarray:
    """Create a sample embedding vector."""
    # Create a normalized random vector
    embedding = np.random.randn(512).astype(np.float32)
    embedding = embedding / np.linalg.norm(embedding)
    return embedding


@pytest.fixture
def sample_embeddings() -> list:
    """Create multiple sample embeddings."""
    embeddings = []
    for _ in range(5):
        embedding = np.random.randn(512).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        embeddings.append(embedding)
    return embeddings


@pytest.fixture
def clip_config(temp_dir: Path) -> CLIPConfig:
    """Create a CLIP configuration for testing."""
    return CLIPConfig(
        model_name=CLIPModelVariant.VIT_B_32,
        device=DeviceType.CPU,  # Use CPU for tests
        batch_size=2,
        normalize_embeddings=True,
        cache_embeddings=True,
        max_cache_size=10,
    )


@pytest.fixture
def text_config(temp_dir: Path) -> TextEncoderConfig:
    """Create a text encoder configuration for testing."""
    return TextEncoderConfig(
        model_name=TextModelVariant.ALL_MINILM_L6_V2,
        device=DeviceType.CPU,  # Use CPU for tests
        batch_size=2,
        max_sequence_length=128,
        normalize_embeddings=True,
        cache_embeddings=True,
        max_cache_size=10,
    )


@pytest.fixture
def model_manager_config(temp_dir: Path) -> ModelManagerConfig:
    """Create a model manager configuration for testing."""
    return ModelManagerConfig(
        cache_dir=temp_dir / "models",
        enable_model_caching=True,
        max_models_in_memory=2,
        memory_cleanup_threshold=0.8,
        model_load_timeout=60,
        enable_performance_monitoring=False,  # Disable for tests
    )


@pytest.fixture
def mock_clip_model():
    """Mock CLIP model for testing."""
    mock_model = Mock()
    mock_preprocess = Mock()
    
    # Create a proper mock tensor that supports mathematical operations
    def create_mock_tensor(shape, data=None):
        mock_tensor = Mock()
        mock_tensor.shape = shape
        if data is None:
            data = np.random.randn(*shape).astype(np.float32)
        
        mock_tensor.cpu = Mock(return_value=Mock(
            numpy=Mock(return_value=Mock(
                squeeze=Mock(return_value=data.squeeze() if hasattr(data, 'squeeze') else data)
            ))
        ))
        
        # Mock norm operation - return a mock that supports division
        norm_result = Mock()
        mock_tensor.norm = Mock(return_value=norm_result)
        
        # Make the tensor itself support division
        mock_tensor.__truediv__ = Mock(return_value=mock_tensor)
        mock_tensor.__div__ = Mock(return_value=mock_tensor)
        
        return mock_tensor
    
    # Mock encode_image method
    def mock_encode_image(image_tensor):
        embedding_data = np.random.randn(512).astype(np.float32)
        # Normalize the embedding to match expected behavior
        embedding_data = embedding_data / np.linalg.norm(embedding_data)
        return create_mock_tensor([1, 512], embedding_data)
    
    # Mock encode_text method
    def mock_encode_text(text_tensor):
        embedding_data = np.random.randn(512).astype(np.float32)
        # Normalize the embedding to match expected behavior
        embedding_data = embedding_data / np.linalg.norm(embedding_data)
        return create_mock_tensor([1, 512], embedding_data)
    
    mock_model.encode_image = mock_encode_image
    mock_model.encode_text = mock_encode_text
    mock_model.eval = Mock()
    mock_model.half = Mock(return_value=mock_model)
    mock_model.cpu = Mock(return_value=mock_model)
    
    # Mock preprocess function
    def mock_preprocess_func(image):
        return create_mock_tensor([1, 3, 224, 224])
    
    mock_preprocess.side_effect = mock_preprocess_func
    
    return mock_model, mock_preprocess


@pytest.fixture
def mock_sentence_transformer():
    """Mock SentenceTransformer model for testing."""
    mock_model = Mock()
    
    # Mock encode method - CRITICAL FIX: Ensure proper return formats
    def mock_encode(texts, **kwargs):
        # Handle different input types correctly
        is_single_text = isinstance(texts, str)
        
        if is_single_text:
            texts = [texts]
        
        # Return embeddings with the expected shape
        embeddings = []
        for i, _ in enumerate(texts):
            embedding = np.random.randn(384).astype(np.float32)
            if kwargs.get('normalize_embeddings', False):
                embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding)
        
        # CRITICAL: Match real SentenceTransformer behavior:
        # - Single string input: returns 1D array (384,)
        # - List input (even with one item): returns 2D array (n, 384)
        if is_single_text:
            return embeddings[0]  # Return 1D array (384,)
        else:
            return np.array(embeddings)  # Return 2D array (n, 384)
    
    mock_model.encode = mock_encode
    mock_model.max_seq_length = 512
    mock_model.cpu = Mock(return_value=mock_model)
    
    return mock_model


@pytest.fixture
def mock_torch():
    """Mock torch functions for testing."""
    # Create a proper mock for torch.no_grad context manager
    class MockNoGradContext:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass
    
    mock_no_grad = Mock(return_value=MockNoGradContext())
    
    with patch('torch.cuda.is_available', return_value=False), \
         patch('torch.cuda.device_count', return_value=0), \
         patch('torch.cuda.empty_cache'), \
         patch('torch.no_grad', mock_no_grad), \
         patch('src.models.clip_encoder.torch.no_grad', mock_no_grad), \
         patch('src.models.text_encoder.torch.no_grad', mock_no_grad), \
         patch('torch.is_grad_enabled', return_value=True), \
         patch('torch._C._set_grad_enabled'), \
         patch('src.models.config.torch.cuda.is_available', return_value=False), \
         patch('src.models.config.torch.backends.mps.is_available', return_value=False), \
         patch('torch.backends.mps.is_available', return_value=False):
        yield


@pytest.fixture
def mock_clip_load(mock_clip_model):
    """Mock clip.load function."""
    with patch('clip.load', return_value=mock_clip_model) as mock_load, \
         patch('src.models.clip_encoder.clip.load', return_value=mock_clip_model):
        yield mock_load


@pytest.fixture
def mock_clip_tokenize():
    """Mock clip.tokenize function."""
    def mock_tokenize_func(texts):
        # Return a mock tensor
        return Mock(
            to=lambda device: Mock(shape=[len(texts), 77])
        )
    
    with patch('clip.tokenize', side_effect=mock_tokenize_func) as mock_tokenize, \
         patch('src.models.clip_encoder.clip.tokenize', side_effect=mock_tokenize_func):
        yield mock_tokenize


@pytest.fixture
def mock_sentence_transformer_load(mock_sentence_transformer):
    """Mock SentenceTransformer loading."""
    with patch('sentence_transformers.SentenceTransformer', return_value=mock_sentence_transformer) as mock_load, \
         patch('src.models.text_encoder.SentenceTransformer', return_value=mock_sentence_transformer):
        yield mock_load


@pytest.fixture
def mock_text_encoder():
    """Mock TextEncoder class to prevent actual model loading."""
    def create_mock_encoder(config=None):
        mock_encoder = Mock()
        mock_encoder.config = config or Mock()
        
        # If no config provided, set default values
        if not config:
            mock_encoder.config.model_name = Mock()
            mock_encoder.config.model_name.value = "all-MiniLM-L6-v2"
            mock_encoder.config.actual_device = "cpu"
            mock_encoder.config.embedding_dimension = 384
        
        # Set attributes from config if provided
        if config:
            mock_encoder.config = config
            mock_encoder.device = config.actual_device
            mock_encoder.model = Mock()
            mock_encoder.preprocessor = Mock()
            mock_encoder._embedding_cache = {}
            mock_encoder._performance_stats = {
                "texts_processed": 0,
                "total_inference_time": 0.0,
                "cache_hits": 0,
                "preprocessing_time": 0.0,
            }
        
        # Create fresh embeddings each time to avoid shared state
        def mock_encode_text(*args, **kwargs):
            embedding = np.random.randn(384).astype(np.float32)
            # Normalize the embedding to match expected behavior
            return embedding / np.linalg.norm(embedding)
        
        def mock_encode_batch(texts, **kwargs):
            # Return a list of numpy arrays for batch processing
            embeddings = []
            for _ in texts:
                embedding = np.random.randn(384).astype(np.float32)
                # Normalize the embedding to match expected behavior
                embedding = embedding / np.linalg.norm(embedding)
                embeddings.append(embedding)
            return embeddings
        
        def mock_calculate_similarity(emb1, emb2, method="cosine"):
            return 0.8  # Mock similarity score
        
        def mock_find_most_similar(query_embedding, candidate_embeddings, top_k=5):
            results = []
            for i in range(min(len(candidate_embeddings), top_k)):
                results.append((i, 0.9 - i * 0.1))
            return results
        
        def mock_semantic_search(query, corpus, top_k=5, preprocess=True):
            results = []
            for i, text in enumerate(corpus[:top_k]):
                results.append({
                    "index": i,
                    "text": text,
                    "score": 0.9 - i * 0.1
                })
            return results
        
        def mock_get_performance_stats():
            return {
                "texts_processed": 10,
                "total_inference_time": 1.0,
                "cache_hits": 2,
                "preprocessing_time": 0.1,
                "avg_inference_time": 0.1,
                "avg_preprocessing_time": 0.01,
                "cache_hit_rate": 0.2,
            }
        
        def mock_clear_cache():
            pass
        
        def mock_get_embedding_dimension():
            return 384
        
        mock_encoder.encode_text = Mock(side_effect=mock_encode_text)
        mock_encoder.encode_batch = Mock(side_effect=mock_encode_batch)
        mock_encoder.calculate_similarity = Mock(side_effect=mock_calculate_similarity)
        mock_encoder.find_most_similar = Mock(side_effect=mock_find_most_similar)
        mock_encoder.semantic_search = Mock(side_effect=mock_semantic_search)
        mock_encoder.get_performance_stats = Mock(side_effect=mock_get_performance_stats)
        mock_encoder.clear_cache = Mock(side_effect=mock_clear_cache)
        mock_encoder.get_embedding_dimension = Mock(side_effect=mock_get_embedding_dimension)
        
        return mock_encoder
    
    return create_mock_encoder


@pytest.fixture
def mock_psutil():
    """Mock psutil for system monitoring."""
    mock_memory = Mock()
    mock_memory.percent = 50.0
    mock_memory.available = 8 * 1024**3  # 8GB
    
    with patch('psutil.virtual_memory', return_value=mock_memory):
        yield


@pytest.fixture(autouse=True)
def reset_model_manager():
    """Reset model manager singleton between tests."""
    from src.models.model_manager import reset_model_manager
    yield
    reset_model_manager()


@pytest.fixture(autouse=True)
def mock_all_models(mock_clip_load, mock_clip_tokenize, mock_sentence_transformer_load, mock_torch, mock_psutil):
    """Fixture that mocks all model dependencies."""
    # Mock PIL.Image operations with proper isinstance support
    with patch('PIL.Image.Image', MockPILImage), \
         patch('src.models.clip_encoder.Image.Image', MockPILImage), \
         patch('PIL.Image.open') as mock_image_open, \
         patch('src.models.clip_encoder.Image.open') as mock_clip_image_open, \
         patch('src.models.model_manager.CLIPEncoder') as mock_clip_encoder_class:
        
        # Create a mock CLIP encoder that doesn't actually load models
        def create_clip_encoder_mock(config=None):
            mock_clip = Mock()
            mock_clip.config = config or Mock()
            if not config:
                mock_clip.config.model_name = Mock()
                mock_clip.config.model_name.value = "ViT-B/32"
                mock_clip.config.actual_device = "cpu"
            
            def mock_encode_image(*args, **kwargs):
                return np.random.randn(512).astype(np.float32)
                
            def mock_encode_text_clip(*args, **kwargs):
                return np.random.randn(512).astype(np.float32)
            
            mock_clip.encode_image = Mock(side_effect=mock_encode_image)
            mock_clip.encode_text = Mock(side_effect=mock_encode_text_clip)
            return mock_clip
        
        mock_clip_encoder_class.side_effect = create_clip_encoder_mock
        
        # Mock Image.open to return our MockPILImage
        mock_image_open.return_value = MockPILImage('RGB', (224, 224))
        mock_clip_image_open.return_value = MockPILImage('RGB', (224, 224))
        
        yield


# Parametrized fixtures for testing different model variants
@pytest.fixture(params=[
    CLIPModelVariant.VIT_B_32,
    CLIPModelVariant.VIT_B_16,
    CLIPModelVariant.VIT_L_14,
])
def clip_model_variant(request):
    """Parametrized CLIP model variants for testing."""
    return request.param


@pytest.fixture(params=[
    TextModelVariant.ALL_MINILM_L6_V2,
    TextModelVariant.ALL_MPNET_BASE_V2,
    TextModelVariant.MULTI_QA_MINILM_L6_COS_V1,
])
def text_model_variant(request):
    """Parametrized text model variants for testing."""
    return request.param


@pytest.fixture(params=[DeviceType.CPU, DeviceType.CUDA, DeviceType.AUTO])
def device_type(request):
    """Parametrized device types for testing."""
    return request.param