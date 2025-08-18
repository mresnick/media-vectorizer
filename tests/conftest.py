"""Global test configuration and fixtures."""

import sys
from unittest.mock import Mock, MagicMock
import pytest

# CRITICAL: Mock AI libraries BEFORE any other imports to prevent hanging
# This must happen at module level, before any src.models imports
def _mock_ai_libraries():
    """Mock all AI libraries to prevent hanging during test imports."""
    
    import numpy as np
    
    # Mock PyTorch and related
    torch_mock = MagicMock()
    torch_mock.cuda = MagicMock()
    # Allow individual tests to override these values with their own patches
    torch_mock.cuda.is_available = Mock(return_value=False)
    torch_mock.cuda.device_count = Mock(return_value=0)
    torch_mock.cuda.empty_cache = Mock()
    torch_mock.device = Mock(return_value="cpu")
    
    # Create a proper context manager for torch.no_grad
    class MockNoGradContext:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass
    
    torch_mock.no_grad = Mock(return_value=MockNoGradContext())
    torch_mock.tensor = Mock(return_value=MagicMock())
    torch_mock.backends = MagicMock()
    torch_mock.backends.mps = MagicMock()
    torch_mock.backends.mps.is_available = Mock(return_value=False)
    sys.modules['torch'] = torch_mock
    sys.modules['torch.nn'] = MagicMock()
    sys.modules['torch.nn.functional'] = MagicMock()
    sys.modules['torch.cuda'] = torch_mock.cuda
    sys.modules['torch.backends'] = torch_mock.backends
    
    # Mock CLIP
    clip_mock = MagicMock()
    
    # Create proper tensor mock that supports mathematical operations
    class MockTensor:
        def __init__(self, shape, data=None):
            self.shape = shape
            self.data = data if data is not None else np.random.randn(*shape).astype(np.float32)
        
        def cpu(self):
            return self
        
        def numpy(self):
            return self
        
        def squeeze(self):
            return self.data.squeeze() if hasattr(self.data, 'squeeze') else self.data
        
        def norm(self, dim=-1, keepdim=True):
            norm_val = np.linalg.norm(self.data)
            return MockTensor([1] if keepdim else [], np.array([norm_val]))
        
        def __truediv__(self, other):
            if hasattr(other, 'data'):
                return MockTensor(self.shape, self.data / other.data)
            return MockTensor(self.shape, self.data / other)
        
        def to(self, device):
            return self
        
        def unsqueeze(self, dim):
            return self
    
    # Create a base embedding template for consistent similarity
    _base_embedding = np.random.randn(512).astype(np.float32)
    _base_embedding = _base_embedding / np.linalg.norm(_base_embedding)
    
    # Mock model and preprocess function
    def mock_model_encode_image(tensor):
        # Create embeddings that are similar to base but with some variation
        embedding = _base_embedding.copy()
        # Add very small random noise to create variation while keeping high similarity
        noise = np.random.randn(512).astype(np.float32) * 0.02  # Much smaller noise
        embedding = embedding + noise
        embedding = embedding / np.linalg.norm(embedding)  # Renormalize
        return MockTensor([1, 512], embedding.reshape(1, 512))
    
    def mock_model_encode_text(tensor):
        # Similar logic for text embeddings
        embedding = _base_embedding.copy()
        noise = np.random.randn(512).astype(np.float32) * 0.02  # Much smaller noise
        embedding = embedding + noise
        embedding = embedding / np.linalg.norm(embedding)
        return MockTensor([1, 512], embedding.reshape(1, 512))
    
    def mock_preprocess(image):
        return MockTensor([3, 224, 224], np.random.randn(3, 224, 224).astype(np.float32))
    
    mock_model = MagicMock()
    mock_model.encode_image = mock_model_encode_image
    mock_model.encode_text = mock_model_encode_text
    mock_model.eval = Mock()
    mock_model.half = Mock(return_value=mock_model)
    mock_model.cpu = Mock(return_value=mock_model)
    
    clip_mock.load = Mock(return_value=(mock_model, mock_preprocess))
    clip_mock.available_models = Mock(return_value=["ViT-B/32"])
    
    # Mock tokenize function
    def mock_tokenize(texts):
        mock_token_tensor = MockTensor([len(texts) if isinstance(texts, list) else 1, 77])
        mock_token_tensor.to = Mock(return_value=mock_token_tensor)
        return mock_token_tensor
    
    clip_mock.tokenize = mock_tokenize
    
    sys.modules['clip'] = clip_mock
    
    # Mock sentence-transformers
    sentence_transformers_mock = MagicMock()
    
    # Create a proper mock SentenceTransformer that returns arrays
    def create_sentence_transformer_mock():
        mock_model = MagicMock()
        
        def mock_encode(texts, **kwargs):
            if isinstance(texts, str):
                texts = [texts]
            
            # Return embeddings with the expected shape (384 dimensions)
            embeddings = []
            for _ in texts:
                embedding = np.random.randn(384).astype(np.float32)
                if kwargs.get('normalize_embeddings', False):
                    embedding = embedding / np.linalg.norm(embedding)
                embeddings.append(embedding)
            
            # Always return numpy array - even for single items to maintain consistency
            result = np.array(embeddings)
            return result.squeeze() if len(embeddings) == 1 else result
        
        mock_model.encode = mock_encode
        mock_model.max_seq_length = 512
        mock_model.cpu = Mock(return_value=mock_model)
        return mock_model
    
    sentence_transformers_mock.SentenceTransformer = Mock(side_effect=create_sentence_transformer_mock)
    sys.modules['sentence_transformers'] = sentence_transformers_mock
    
    # Mock transformers
    transformers_mock = MagicMock()
    sys.modules['transformers'] = transformers_mock
    
    # Mock PIL for image processing
    pil_mock = MagicMock()
    sys.modules['PIL'] = pil_mock
    sys.modules['PIL.Image'] = MagicMock()
    
    # Mock numpy to prevent any numerical computation issues
    import numpy as np
    # Keep numpy but ensure it doesn't cause issues
    
    print("AI libraries mocked successfully")

# Execute mocking immediately
_mock_ai_libraries()

# Now safe to import from src
import numpy as np
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

# Test configuration
@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Path to test data directory."""
    return Path(__file__).parent / "fixtures"

@pytest.fixture(scope="session") 
def mock_embeddings() -> np.ndarray:
    """Generate mock embeddings for testing."""
    return np.random.rand(10, 512).astype(np.float32)

@pytest.fixture
def mock_clip_model():
    """Mock CLIP model for testing."""
    model_mock = MagicMock()
    model_mock.encode_image = Mock(return_value=np.random.rand(512).astype(np.float32))
    model_mock.encode_text = Mock(return_value=np.random.rand(512).astype(np.float32))
    return model_mock

@pytest.fixture  
def mock_sentence_transformer():
    """Mock sentence transformer model for testing."""
    model_mock = MagicMock()
    model_mock.encode = Mock(return_value=np.random.rand(512).astype(np.float32))
    return model_mock

@pytest.fixture
def mock_all_models(mock_clip_model, mock_sentence_transformer):
    """Mock all AI models used in tests."""
    return {
        'clip': mock_clip_model,
        'sentence_transformer': mock_sentence_transformer
    }