# Python 3.12 Setup Guide

## Prerequisites

### Python 3.12
The Media Vectorizer project requires Python 3.12 due to compatibility issues between Python 3.13 and the Hugging Face Transformers library. While PyTorch itself supports Python 3.13, the transformers library has breaking changes that cause `TypeError: __mro_entries__ must return a tuple` errors.

### FFmpeg
The project requires FFmpeg for media processing. Make sure FFmpeg is installed and available in your system PATH.

## Installation Options

### Option 1: Using pyenv (Recommended)

```bash
# Install pyenv if not already installed
curl https://pyenv.run | bash

# Install Python 3.12.7 (latest 3.12.x)
pyenv install 3.12.7

# Set as local version for this project
cd /path/to/media-vectorizer
pyenv local 3.12.7

# Verify installation
python --version  # Should show Python 3.12.7
```

### Option 2: Direct Installation

1. Download Python 3.12.7 from [python.org](https://www.python.org/downloads/)
2. Install and ensure it's in your PATH
3. Verify: `python --version`

### Option 3: Using conda/mamba

```bash
# Create new environment with Python 3.12
conda create -n media-vectorizer python=3.12
conda activate media-vectorizer

# Or with mamba
mamba create -n media-vectorizer python=3.12
mamba activate media-vectorizer
```

## Vector Store Setup

The project uses ChromaDB for storing embeddings and metadata locally. No additional database setup is required as ChromaDB handles its own storage.

## Project Setup

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements-dev.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import sentence_transformers; print(f'Sentence-Transformers: {sentence_transformers.__version__}')"
```

## Testing the Setup

```bash
# Run model tests to verify everything works
python -m pytest tests/unit/test_models/ -v

# Run a quick integration test
python -c "
from src.models.text_encoder import TextEncoder
from src.models.config import TextEncoderConfig
config = TextEncoderConfig()
encoder = TextEncoder(config)
result = encoder.encode_text('Hello world')
print(f'Success! Embedding shape: {result.shape}')
"
```

## Project Configuration

The project has been updated to:
- Require Python `>=3.9,<3.13` (excludes Python 3.13)
- Target Python 3.12 for mypy type checking
- Support Python 3.9, 3.10, 3.11, and 3.12 in CI/CD

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure you're using the virtual environment
2. **CUDA not available**: This is normal for CPU-only installations
3. **Model download failures**: Check internet connection and disk space

### Verification Commands

```bash
# Check Python version
python --version

# Check package versions
pip list | grep -E "(torch|transformers|sentence-transformers)"

# Test basic functionality
python -c "import torch, transformers, sentence_transformers; print('All imports successful')"
```

## Next Steps

1. Install Python 3.12 using your preferred method
2. Set up virtual environment
3. Install project dependencies
4. Run tests to verify everything works
5. Begin development!

This setup will provide a stable, production-ready environment for the Media Vectorizer project.