# Media Vectorizer

A powerful AI-driven media processing and search system that creates searchable embeddings from video content, subtitles, and metadata. Built with Python, ChromaDB, CLIP, and Sentence Transformers for efficient semantic search across large media collections.

## Features

### Core Capabilities
- **🎬 Video Processing**: Extract frames with intelligent scene detection and black frame filtering
- **📝 Subtitle Processing**: Parse and index SRT/VTT subtitles with speaker identification
- **🤖 AI-Powered Embeddings**: 
  - CLIP model for visual content understanding
  - Sentence Transformers for semantic text embeddings
- **🔍 Vector Search**: Fast similarity search with optional scene context grouping
- **⚡ Batch Processing**: Efficient processing of large media libraries with resume capability
- **🎯 Scene Detection**: Advanced scene detection using PySceneDetect with configurable sensitivity
- **📊 Progress Tracking**: Comprehensive status tracking and performance monitoring

### Advanced Features
- **Model Management**: Centralized AI model loading with caching and memory optimization
- **Database Migrations**: Robust schema evolution and data migration system
- **Configuration Management**: Environment-based configuration with sensible defaults
- **Comprehensive Testing**: Extensive unit and integration test coverage
- **Docker Support**: Full containerization for easy deployment

## Installation

Choose your preferred installation method:

- [🐳 **Docker Installation**](#docker-installation) - Containerized deployment (Recommended)
- [🐍 **Native Python Installation**](#native-installation) - Direct Python setup

---

## Docker Installation

### Prerequisites

- Docker 20.10+ and Docker Compose 2.0+
- At least 4GB RAM available for containers
- Optional: NVIDIA Docker for GPU acceleration

### Quick Start

1. **Clone and setup:**
```bash
git clone https://github.com/yourusername/media-vectorizer.git
cd media-vectorizer
```

2. **Configure environment:**
```bash
# Copy Docker environment configuration
cp .env.docker .env

# Edit .env if needed (optional for basic usage)
```

3. **Run with Docker:**
```bash
# Process a video file (Dockerfile has default entrypoint)
docker-compose run --rm media-vectorizer process /app/media/your-video.mp4 --series-name "My Series"

# Search content
docker-compose run --rm media-vectorizer search "your search query"

# Check status
docker-compose run --rm media-vectorizer status

# Get help
docker-compose run --rm media-vectorizer --help
```

### Service Profiles

The Docker Compose setup includes multiple profiles for different use cases:

#### Production Profile (default)
```bash
# Run CLI tool (no need to specify python main.py)
docker-compose run --rm media-vectorizer --help
```

#### Development Profile
```bash
# Start development environment with code mounting
docker-compose --profile dev run --rm dev bash

# Or use the Windows batch script
scripts\docker-dev.bat
```

#### Testing Profile
```bash
# Run tests with coverage
docker-compose --profile test run --rm test

# Or use the Windows batch script
scripts\docker-test.bat
```

### Volume Configuration

Configure volumes in `docker-compose.yml` to mount your media files:

```yaml
volumes:
  - ./media:/app/media:ro          # Your media library (read-only)
  - ./data:/app/data               # Database and ChromaDB storage
  - ./frames:/app/frames           # Extracted frames storage
  - model_cache:/app/.cache        # AI model cache (persistent)
```

**Volume Setup:**
```bash
# Create required directories
mkdir -p media data frames

# Copy your media files to the media directory
cp /path/to/your/videos/* ./media/
```

### Docker Environment Configuration

The `.env.docker` file contains Docker-specific settings:

```bash
# Essential Docker settings
MEDIA_PATH=/app/media           # Container media path
FRAMES_PATH=/app/frames         # Container frames path

# ChromaDB Configuration (choose one approach)
CHROMA_BASE_DIRECTORY=/app/data/databases    # For organized multi-series structure
# OR
CHROMA_PERSIST_DIRECTORY=/app/data/chroma    # For single database approach

# Processing settings
FRAME_EXTRACTION_INTERVAL=5
BATCH_SIZE=32
MAX_WORKERS=4

# AI Model settings
CLIP_MODEL=ViT-B/32
SENTENCE_MODEL=all-MiniLM-L6-v2
DEVICE=cpu                      # Use 'cuda' if GPU support available
```

### Docker Usage Examples

#### Media Processing
```bash
# Process a single video
docker-compose run --rm media-vectorizer \
  process /app/media/video.mp4 --series-name "Series Name"

# Process entire directory
docker-compose run --rm media-vectorizer \
  process /app/media --series-name "Series" --recursive

# Process with custom settings
docker-compose run --rm media-vectorizer \
  process /app/media/video.mp4 --series-name "Series" --frame-interval 10 --batch-size 16
```

#### Searching Content
```bash
# Text search
docker-compose run --rm media-vectorizer \
  search "dialogue or scene description"

# Image similarity search
docker-compose run --rm media-vectorizer \
  search /app/media/query-image.jpg --type image

# Search with filters
docker-compose run --rm media-vectorizer \
  search "action scene" --series "Series Name" --limit 20
```

#### Development Workflow
```bash
# Interactive development shell
docker-compose --profile dev run --rm dev bash

# Run tests in container
docker-compose --profile test run --rm test

# View logs
docker-compose logs -f

# Clean up containers
docker-compose down
docker system prune -f
```

### Docker Troubleshooting

#### Common Issues

**Permission Issues:**
```bash
# Fix volume permissions (Linux/Mac)
sudo chown -R $(id -u):$(id -g) ./data ./frames

# Windows: Ensure Docker has access to drive
```

**Memory Issues:**
```bash
# Reduce batch size in .env
BATCH_SIZE=16
MAX_WORKERS=2

# Or allocate more memory to Docker
# Docker Desktop -> Settings -> Resources -> Memory
```

**Model Download Failures:**
```bash
# Clear model cache and retry
docker-compose down
docker volume rm media-vectorizer_model_cache
docker-compose run --rm media-vectorizer --help
```

**Container Build Issues:**
```bash
# Rebuild containers
docker-compose build --no-cache

# Clean Docker system
docker system prune -a
```

---

## Native Installation

### Prerequisites

- Python 3.9+ (3.11+ recommended)
- FFmpeg (for video processing)
- Optional: CUDA-capable GPU for faster AI inference

### Setup Process

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/media-vectorizer.git
cd media-vectorizer
```

2. **Set up Python environment:**
```bash
# Windows
scripts\setup-python.bat

# Linux/macOS
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. **Configure environment:**
```bash
cp .env.example .env
# Edit .env with your configuration
```

### Basic Usage

The following examples work for both installation methods. For Docker, prefix commands with `docker-compose run --rm media-vectorizer`.

#### Process Media Files

**Native Python:**
```bash
# Process a single video file with series name
python main.py process /path/to/video.mp4 --series-name "My Series"

# Process an entire directory recursively
python main.py process /path/to/media --series-name "TV Series" --recursive

# Process with custom frame interval (default: 5 seconds)
python main.py process /path/to/video.mp4 --series-name "Series" --frame-interval 10

# Resume interrupted processing
python main.py process /path/to/media --series-name "Series" --resume
```

**Docker:**
```bash
# Process a single video file with series name
docker-compose run --rm media-vectorizer process /app/media/video.mp4 --series-name "My Series"

# Process an entire directory recursively
docker-compose run --rm media-vectorizer process /app/media --series-name "TV Series" --recursive

# Process with custom frame interval
docker-compose run --rm media-vectorizer process /app/media/video.mp4 --series-name "Series" --frame-interval 10
```

#### Search Content

**Native Python:**
```bash
# Text search across subtitles and metadata
python main.py search "specific dialogue or scene description"

# Image similarity search
python main.py search /path/to/query/image.jpg --type image

# Search with scene context grouping
python main.py search "action scene" --scene-context

# Search with filters
python main.py search "dialogue text" --series "Series Name" --limit 20
```

**Docker:**
```bash
# Text search across subtitles and metadata
docker-compose run --rm media-vectorizer search "specific dialogue or scene description"

# Image similarity search
docker-compose run --rm media-vectorizer search /app/media/query-image.jpg --type image

# Search with scene context grouping
docker-compose run --rm media-vectorizer search "action scene" --scene-context
```

#### Check Status

**Native Python:**
```bash
# View processing status and database statistics
python main.py status
```

**Docker:**
```bash
# View processing status and database statistics
docker-compose run --rm media-vectorizer status
```

## Architecture Overview

The Media Vectorizer uses a ChromaDB-focused architecture with the following key components:

- **CLI Interface**: Command-line tool for processing and searching ([`main.py`](main.py), [`src/cli/cli.py`](src/cli/cli.py))
- **Video Processor**: Frame extraction and scene detection ([`src/processors/video_processor.py`](src/processors/video_processor.py))
- **Subtitle Processor**: Text extraction and speaker identification ([`src/processors/subtitle_processor.py`](src/processors/subtitle_processor.py))
- **AI Models**: CLIP and text encoders with centralized management ([`src/models/`](src/models/))
- **Vector Database**: ChromaDB with series isolation ([`src/database/vector_db.py`](src/database/vector_db.py))
- **Scene Detection**: Advanced scene detection using PySceneDetect ([`src/processors/scene_detector.py`](src/processors/scene_detector.py))

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed system design.

## Configuration

### Environment Variables

The application uses environment variables for configuration. Copy `.env.example` to `.env` and modify as needed:

```bash
# Media Processing Paths
MEDIA_PATH=./media                    # Path to your media library
FRAMES_PATH=./frames                  # Where extracted frames are stored
FRAME_EXTRACTION_INTERVAL=5           # Seconds between frame extractions

# AI Models Configuration
CLIP_MODEL=ViT-B/32                   # CLIP model for image embeddings
SENTENCE_MODEL=all-MiniLM-L6-v2       # Sentence transformer for text
DEVICE=cuda                           # Use 'cuda' for GPU, 'cpu' for CPU only
MODEL_CACHE_DIR=./.cache/models       # Where models are cached

# Vector Database (ChromaDB) - Series Isolation
CHROMA_BASE_DIRECTORY=./databases     # Base directory for all ChromaDB databases (optional)
CHROMA_PERSIST_DIRECTORY=./chroma     # Default ChromaDB storage location
VECTOR_DIMENSION=512                  # Embedding vector dimensions
MAX_SEARCH_RESULTS=100                # Maximum search results returned

# Processing Configuration
BATCH_SIZE=32                         # Processing batch size
MAX_WORKERS=4                         # Number of parallel workers
MAX_VIDEO_SIZE_MB=1000                # Maximum video file size in MB

# Logging
LOG_LEVEL=INFO                        # DEBUG, INFO, WARNING, ERROR
DEBUG=false                           # Enable debug mode
ENVIRONMENT=offline                   # Environment type
```

### ChromaDB Directory Configuration

The system supports flexible ChromaDB database organization with two key environment variables:

```bash
# ChromaDB Directory Options
CHROMA_BASE_DIRECTORY=/my/databases   # Base directory for all databases (creates series subdirectories)
CHROMA_PERSIST_DIRECTORY=./chroma     # Default database directory (used if base not set)
```

**Configuration Priority:**
1. CLI `--db-base-dir` option (highest priority)
2. `CHROMA_BASE_DIRECTORY` environment variable
3. `CHROMA_PERSIST_DIRECTORY` environment variable (fallback)

**Directory Structure Examples:**

With `CHROMA_BASE_DIRECTORY` set:
```
/my/databases/
├── Star_Trek_TNG/
│   ├── chroma.sqlite3
│   └── [collection files]
└── Star_Trek_DS9/
    ├── chroma.sqlite3
    └── [collection files]
```

With `CHROMA_PERSIST_DIRECTORY` only:
```
./chroma/
├── chroma.sqlite3
└── [collection files]
```

### Scene Detection Configuration

Scene detection can be configured through environment variables or config files:

```bash
# Scene Detection Settings
ENABLE_SCENE_DETECTION=true           # Enable scene detection
SCENE_DETECTION_METHOD=content        # 'content' or 'threshold'
SCENE_CONTENT_THRESHOLD=30.0          # Content change threshold
MIN_SCENE_DURATION_SECONDS=2.0        # Minimum scene length
```

## Development

### Native Development Setup

**Running Tests:**
```bash
# Activate virtual environment
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows

# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html --cov-report=term

# Run specific test categories
pytest tests/unit/ -v
pytest tests/integration/ -v

# Run specific test file
pytest tests/unit/test_models/test_clip_encoder.py -v
```

**Code Quality:**
```bash
# Format code with Black
black src/ tests/

# Sort imports with isort
isort src/ tests/

# Run linting with flake8
flake8 src/ tests/

# Type checking with mypy
mypy src/

# Security scanning
bandit -r src/
safety check
```

### Docker Development Workflow

**Quick Setup:**
```bash
# Windows users (automated setup)
scripts\docker-dev.bat

# Linux/macOS users
docker-compose --profile dev up -d
```

**Development Commands:**
```bash
# Interactive development shell
docker-compose --profile dev run --rm dev bash

# Run tests with coverage
docker-compose --profile test run --rm test

# Run specific tests
docker-compose --profile test run --rm test pytest tests/unit/ -v

# Code formatting in container
docker-compose --profile dev run --rm dev black src/ tests/
docker-compose --profile dev run --rm dev isort src/ tests/

# Type checking
docker-compose --profile dev run --rm dev mypy src/
```

**Container Management:**
```bash
# Build containers
docker-compose build

# View logs
docker-compose logs -f

# Clean up
docker-compose down
docker system prune -f

# Rebuild from scratch
docker-compose build --no-cache
```

**Testing in Docker:**
```bash
# Windows users (automated)
scripts\docker-test.bat

# Full test suite with coverage
docker-compose --profile test run --rm test

# Unit tests only
docker-compose --profile test run --rm test pytest tests/unit/ -v

# Integration tests
docker-compose --profile test run --rm test pytest tests/integration/ -v

# View coverage report
# Coverage files are in ./htmlcov/ after running tests
```

## Project Structure

```
media-vectorizer/
├── main.py                           # Main CLI entry point
├── src/
│   ├── cli/                          # Command-line interface
│   │   └── cli.py                    # CLI implementation with series support
│   ├── database/                     # Database components
│   │   ├── vector_db.py              # ChromaDB with series isolation
│   │   └── vector_config.py          # Database configuration
│   ├── models/                       # AI model wrappers
│   │   ├── model_manager.py          # Centralized model management
│   │   ├── clip_encoder.py           # CLIP model wrapper
│   │   ├── text_encoder.py           # Text embedding model
│   │   └── config.py                 # Model configuration
│   ├── processors/                   # Media processing modules
│   │   ├── video_processor.py        # Video frame extraction
│   │   ├── scene_detector.py         # Scene detection with PySceneDetect
│   │   ├── subtitle_processor.py     # Subtitle parsing and processing
│   │   ├── media_scanner.py          # Media file discovery
│   │   ├── config.py                 # Processing configuration
│   │   └── exceptions.py             # Processing exceptions
│   └── utils/                        # Utility modules
│       └── logging.py                # Logging configuration
├── config/
│   └── settings.py                   # Centralized settings management
├── tests/                            # Comprehensive test suite
│   ├── unit/                         # Unit tests
│   │   ├── test_database/            # Database component tests
│   │   ├── test_models/              # AI model tests
│   │   ├── test_processors/          # Processing module tests
│   │   └── test_utils/               # Utility tests
│   ├── integration/                  # Integration tests
│   └── fixtures/                     # Test fixtures and sample data
├── docs/                             # Documentation
│   ├── SCENE_DETECTION_GUIDE.md      # Scene detection guide
│   └── VECTOR_DB_INTEGRATION_GUIDE.md # Database integration guide
├── chroma/                           # Series-specific ChromaDB storage
│   ├── [series_name]/                # Series-specific databases
│   └── *.sqlite3                     # ChromaDB database files
├── frames/                           # Extracted frames storage
│   └── series_[name]/                # Series-specific frame directories
├── media/                            # Media files directory
├── logs/                             # Application logs
├── scripts/                          # Utility scripts
│   ├── docker-dev.bat                # Docker development script
│   ├── docker-test.bat               # Docker testing script
│   └── setup-python.bat              # Python environment setup
├── docker/                           # Docker configurations
│   └── postgres/                     # PostgreSQL setup (if needed)
├── .kilocode/                        # Project rules and conventions
├── requirements.txt                  # Python dependencies
├── requirements-dev.txt              # Development dependencies
├── pyproject.toml                    # Python project configuration
├── pytest.ini                       # Pytest configuration
├── docker-compose.yml                # Docker Compose configuration
├── Dockerfile                       # Docker container definition
└── .env.example                      # Environment variables template
```

## Performance Optimization

### GPU Acceleration
- Set `DEVICE=cuda` if you have an NVIDIA GPU with CUDA support
- Increase `BATCH_SIZE` to 64 or higher with sufficient GPU memory
- Enable mixed precision for faster inference

### Processing Optimization
- Increase `MAX_WORKERS` to match your CPU cores
- Use SSD storage for frames and database for faster I/O
- Adjust `FRAME_EXTRACTION_INTERVAL` based on content density

### Memory Management
- Reduce `BATCH_SIZE` if experiencing memory issues
- Lower `MAX_WORKERS` for single-threaded processing on limited memory systems
- Monitor usage with `htop` (Linux) or Task Manager (Windows)

## Troubleshooting

### Native Installation Issues

#### Model Loading Failures
```bash
# Clear model cache if download fails
rm -rf .cache/models  # Linux/macOS
rmdir /s .cache\models  # Windows

# Check internet connection and disk space
# Models are automatically downloaded on first use
```

#### CUDA/GPU Issues
```bash
# Use CPU if CUDA issues occur
# Edit .env file: DEVICE=cpu

# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

#### Processing Errors
```bash
# Test video file with FFmpeg
ffmpeg -i /path/to/video.mp4 -t 10 -f null -

# Check video format support
python main.py --help
```

#### Database Issues
```bash
# Reset ChromaDB (WARNING: deletes all data)
rm -rf ./chroma

# Check database status
python main.py status
```

### Docker-Specific Issues

#### Container Build Problems
```bash
# Clean build (removes cache)
docker-compose build --no-cache

# Clean Docker system
docker system prune -a

# Check Docker version
docker --version
docker-compose --version
```

#### Volume Mount Issues
```bash
# Fix permissions (Linux/macOS)
sudo chown -R $(id -u):$(id -g) ./data ./frames ./media

# Windows: Ensure Docker Desktop has drive access
# Docker Desktop -> Settings -> Resources -> File Sharing
```

#### Memory and Performance Issues
```bash
# Reduce resource usage in .env
BATCH_SIZE=16
MAX_WORKERS=2

# Monitor container resource usage
docker stats

# Increase Docker memory limit
# Docker Desktop -> Settings -> Resources -> Memory (8GB+ recommended)
```

#### Model Download in Docker
```bash
# Clear model cache volume
docker-compose down
docker volume rm media-vectorizer_model_cache

# Force model redownload
docker-compose run --rm media-vectorizer --help
```

#### Network and Service Issues
```bash
# Check container logs
docker-compose logs media-vectorizer
docker-compose logs -f  # Follow logs

# Restart services
docker-compose restart

# Check service health
docker-compose ps
```

#### Video Processing in Docker
```bash
# Test FFmpeg in container
docker-compose run --rm media-vectorizer ffmpeg -version

# Test video file
docker-compose run --rm media-vectorizer \
  ffmpeg -i /app/media/video.mp4 -t 10 -f null -

# Check mounted volumes
docker-compose run --rm media-vectorizer ls -la /app/media
```

### General Debugging Tips

#### Enable Debug Logging
```bash
# Native: Edit .env file
DEBUG=true
LOG_LEVEL=DEBUG

# Docker: Edit .env file or use environment override
docker-compose run --rm -e DEBUG=true -e LOG_LEVEL=DEBUG media-vectorizer python main.py status
```

#### Performance Monitoring
```bash
# Native Python
pip install psutil
python -c "import psutil; print(f'CPU: {psutil.cpu_percent()}%, Memory: {psutil.virtual_memory().percent}%')"

# Docker
docker stats --no-stream
```

#### Getting Help
```bash
# Show CLI help
python main.py --help                           # Native
docker-compose run --rm media-vectorizer --help  # Docker

# Show command-specific help
python main.py process --help                   # Native
docker-compose run --rm media-vectorizer process --help  # Docker
```

## Advanced Features

### Scene Detection
The system includes advanced scene detection capabilities using PySceneDetect:
- Content-based scene detection with configurable sensitivity
- Automatic scene boundary identification
- Scene context integration in search results
- Support for different detection methods (content, threshold)

### Model Management
Centralized AI model management with:
- Automatic model downloading and caching
- Performance monitoring and statistics
- Memory-efficient model loading
- Support for multiple model variants

### Vector Search
Sophisticated vector search capabilities:
- Similarity search with configurable thresholds
- Scene context grouping for better results
- Metadata filtering support
- Batch search operations

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Choose your development environment:
   - **Docker** (recommended): `scripts\docker-dev.bat` or `docker-compose --profile dev up`
   - **Native Python**: Follow [native installation](#native-installation) steps
4. Follow the coding standards defined in `.kilocode/rules/`
5. Add comprehensive tests for new features
6. Run tests: `docker-compose --profile test run --rm test` or `pytest`
7. Commit your changes (`git commit -m 'feat: add amazing feature'`)
8. Push to the branch (`git push origin feature/amazing-feature`)
9. Open a Pull Request

Please follow the development workflow defined in [`.kilocode/rules/development-workflow.md`](.kilocode/rules/development-workflow.md).

### Development Environment Comparison

| Feature | Docker | Native Python |
|---------|--------|---------------|
| **Setup Time** | Fast (one command) | Moderate (manual setup) |
| **Isolation** | Complete | Depends on venv |
| **Dependencies** | Automated | Manual management |
| **GPU Support** | Requires NVIDIA Docker | Direct CUDA access |
| **Performance** | Slight overhead | Native performance |
| **Debugging** | Container logs | Direct debugging |
| **Best For** | Production deployment, CI/CD | Development, debugging |

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Documentation

For detailed information, see:
- [Architecture Overview](ARCHITECTURE.md) - System design and components
- [Scene Detection Guide](docs/SCENE_DETECTION_GUIDE.md) - Scene detection setup and usage
- [Vector Database Integration Guide](docs/VECTOR_DB_INTEGRATION_GUIDE.md) - Database setup and usage
- [Python Setup Guide](PYTHON_SETUP.md) - Detailed Python environment setup

## Acknowledgments

- [OpenAI CLIP](https://github.com/openai/CLIP) for vision-language understanding
- [Sentence Transformers](https://www.sbert.net/) for semantic text embeddings
- [ChromaDB](https://www.trychroma.com/) for vector database functionality
- [PySceneDetect](https://pyscenedetect.readthedocs.io/) for intelligent scene detection
- [FFmpeg](https://ffmpeg.org/) for video processing capabilities