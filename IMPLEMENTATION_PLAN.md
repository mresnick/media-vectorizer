# Media Vectorizer - Implementation Plan

## Overview

The Media Vectorizer is a CLI-based system that creates searchable embeddings from video content using ChromaDB with series isolation architecture.

## System Architecture

### Core Architecture
The system uses a CLI-based approach with ChromaDB for vector storage:

```bash
# Actual project structure
media-vectorizer/
├── main.py                  # Main CLI entry point
├── src/
│   ├── cli/                # Command-line interface
│   ├── processors/         # Media processing modules
│   ├── models/            # AI model wrappers
│   ├── database/          # ChromaDB vector database
│   └── utils/             # Utility functions
├── config/                # Configuration files
├── docker/                # Docker configurations
├── scripts/               # Deployment and utility scripts
├── tests/                 # Unit and integration tests
├── docs/                  # Documentation
├── chroma/                # Series-specific ChromaDB storage
└── frames/               # Extracted frames storage
```

### Core Dependencies Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install core packages
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers sentence-transformers
pip install chromadb
pip install opencv-python ffmpeg-python pysrt
pip install pydantic python-dotenv
```

## Phase 2: Core Processing Pipeline

### Video Processing Implementation
```python
# src/processors/video_processor.py
class VideoProcessor:
    def __init__(self, frame_interval=5):
        self.frame_interval = frame_interval
    
    def extract_frames(self, video_path, output_dir):
        """Extract frames at specified intervals"""
        pass
    
    def extract_metadata(self, video_path):
        """Extract video metadata (duration, resolution, etc.)"""
        pass
    
    def is_valid_frame(self, frame):
        """Filter out black frames and transitions"""
        pass
```

### Subtitle Processing Implementation
```python
# src/processors/subtitle_processor.py
class SubtitleProcessor:
    def extract_subtitles(self, video_path):
        """Extract embedded subtitles or load SRT files"""
        pass
    
    def clean_dialogue(self, text):
        """Clean and normalize subtitle text"""
        pass
    
    def identify_speaker(self, dialogue_line):
        """Attempt to identify speaker from context"""
        pass
```

## Phase 3: AI Model Integration

### CLIP Integration
```python
# src/models/clip_encoder.py
import clip
import torch
from PIL import Image

class CLIPEncoder:
    def __init__(self, model_name="ViT-B/32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load(model_name, device=self.device)
    
    def encode_image(self, image_path):
        """Generate CLIP embedding for image"""
        image = Image.open(image_path)
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()
    
    def encode_text(self, text):
        """Generate CLIP embedding for text"""
        text_input = clip.tokenize([text]).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_input)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        
        return text_features.cpu().numpy()
```

### Sentence Transformer Integration
```python
# src/models/text_encoder.py
from sentence_transformers import SentenceTransformer

class TextEncoder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def encode_text(self, texts):
        """Generate sentence embeddings"""
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(texts)
        return embeddings
```

## Vector Database Architecture

### ChromaDB with Series Isolation
The project uses ChromaDB with series isolation implemented in [`src/database/vector_db.py`](src/database/vector_db.py):

- **Series Isolation**: Each series gets its own ChromaDB database for complete data separation
- **Dual Collections**: Each series database contains `images` and `text` collections
- **Processing Markers**: Filesystem-based resume capability for interrupted operations
- **Scene Detection Integration**: PySceneDetect integration for intelligent frame context

#### Key Features:
- Series-specific databases in `./chroma/{series_name}/`
- Comprehensive metadata storage including scene context
- Resume capability using `.processing_markers/`
- Support for video metadata (resolution, fps, codec, etc.)

## CLI Processing System

### Direct Processing with Resume Support
The system provides direct CLI processing with resume capability:

```python
# main.py - CLI Entry Point
python main.py process /path/to/media --series-name "Series Name"
python main.py search "query text" --series "Series Name"
python main.py status
python main.py list-series
```

### Media Scanner and Processing
Implemented in [`src/processors/media_scanner.py`](src/processors/media_scanner.py) and [`src/cli/cli.py`](src/cli/cli.py):

- **Recursive directory scanning** with video format detection
- **Processing markers** for resume capability using filesystem markers
- **Series-based organization** with metadata extraction
- **Batch processing** with configurable intervals and batch sizes
- **Progress tracking** with detailed logging

#### Key Features:
- Support for MKV, MP4, AVI, MOV, WMV, FLV formats
- Processing markers in `{media_path}/.processing_markers/`
- Scene detection integration with configurable sensitivity
- Automatic subtitle processing (SRT files)

## CLI Search Interface

### Command-Line Search Interface
The system provides comprehensive CLI search capabilities:

```python
# CLI Search Commands
python main.py search "dialogue text" --series "Series Name"
python main.py search /path/to/image.jpg --type image --series "Series Name"
python main.py search "action scene" --scene-context --limit 20
```

### Search Features (IMPLEMENTED):
- **Text Search**: Semantic search across subtitle content
- **Image Search**: CLIP-based visual similarity search
- **Scene Context**: Optional scene grouping for better results
- **Series Filtering**: Search within specific series
- **Metadata Integration**: Rich results with episode, timestamp, and scene context

#### Status and Management Commands:
```bash
python main.py status                    # Overall system status
python main.py list-series              # List all processed series
python main.py series-info "Series"     # Detailed series information
```

## Configuration & Deployment

### Docker Configuration
The system includes comprehensive Docker support:

```dockerfile
# Dockerfile (CLI-focused)
FROM python:3.11-slim

# Install system dependencies including FFmpeg
RUN apt-get update && apt-get install -y \
    ffmpeg \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create required directories
RUN mkdir -p /app/media /app/frames /app/chroma

# Set main.py as default entry point
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
```

```yaml
# docker-compose.yml (Current)
version: '3.8'

services:
  media-vectorizer:
    build: .
    environment:
      - CHROMA_PERSIST_DIRECTORY=/app/chroma
      - MEDIA_PATH=/app/media
      - FRAMES_PATH=/app/frames
    volumes:
      - ./media:/app/media:ro           # Media files (read-only)
      - ./chroma:/app/chroma           # Series databases
      - ./frames:/app/frames           # Extracted frames
      - model_cache:/app/.cache        # AI model cache
    profiles:
      - default
  
  # Development profile
  dev:
    extends: media-vectorizer
    volumes:
      - .:/app                         # Mount source code
    command: ["bash"]
    profiles:
      - dev
      
  # Test profile
  test:
    extends: media-vectorizer
    command: ["pytest", "--cov=src", "--cov-report=html", "--cov-report=term"]
    profiles:
      - test

volumes:
  model_cache:
```

### Environment Configuration
```bash
# .env
HOST_MEDIA_PATH=/path/to/your/media/collection

# Processing Configuration
FRAME_INTERVAL=5
BATCH_SIZE=32
MAX_WORKERS=4

# AI Models
CLIP_MODEL=ViT-B/32
SENTENCE_MODEL=all-MiniLM-L6-v2
DEVICE=cuda
```

## Current Deployment Commands

```bash
# Initial setup
git clone <repository>
cd media-vectorizer
cp .env.example .env
# Edit .env with your configuration

# Native Python setup
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Docker setup
docker-compose build

# Processing commands (Native)
python main.py process /path/to/media --series-name "Series Name"
python main.py search "query text" --series "Series Name"
python main.py status

# Processing commands (Docker)
docker-compose run --rm media-vectorizer process /app/media/video.mp4 --series-name "Series"
docker-compose run --rm media-vectorizer search "query text" --series "Series"
docker-compose run --rm media-vectorizer status

# Development workflow
scripts\docker-dev.bat        # Windows
docker-compose --profile dev up  # Linux/macOS

# Testing
scripts\docker-test.bat       # Windows
docker-compose --profile test run --rm test  # Linux/macOS
```

## Current Testing Strategy (IMPLEMENTED)

### Unit Tests (IMPLEMENTED)
Located in `tests/unit/`:
- Video and subtitle processors
- ChromaDB vector database operations
- AI model wrappers and encoders
- CLI interface components
- Scene detection functionality

### Integration Tests (IMPLEMENTED)
Located in `tests/integration/`:
- End-to-end processing pipeline
- Search accuracy validation
- Database migration testing
- Docker container functionality

### Test Execution
```bash
# Native Python
pytest                                    # All tests
pytest tests/unit/ -v                    # Unit tests only
pytest --cov=src --cov-report=html      # With coverage

# Docker
docker-compose --profile test run --rm test                    # Full test suite
docker-compose --profile test run --rm test pytest tests/unit/ -v  # Unit tests only
```

## Key Implementation Notes

### What's Different from Original Plan:
1. **No PostgreSQL**: Uses ChromaDB exclusively with metadata in the same database
2. **No API Server**: CLI-only interface instead of FastAPI REST API
3. **No Celery**: Direct processing with filesystem-based resume markers
4. **Series Isolation**: Each series gets its own ChromaDB database
5. **Scene Detection**: Integrated PySceneDetect for intelligent frame context

### What's Implemented and Working:
1. **Video Processing**: Frame extraction with scene detection
2. **Subtitle Processing**: SRT file parsing and speaker identification
3. **AI Models**: CLIP and sentence transformers with centralized management
4. **Vector Storage**: ChromaDB with comprehensive metadata
5. **Search**: Text and image similarity search with scene context
6. **Docker Support**: Complete containerization with development profiles
7. **Testing**: Comprehensive unit and integration test coverage

This implementation provides a robust, production-ready media vectorization system with a simplified architecture focused on CLI usage and series isolation.