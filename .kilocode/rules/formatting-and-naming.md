# Media Vectorizer - Formatting and Naming Conventions

## Project Overview
This document establishes consistent formatting and naming conventions for the Media Vectorizer project to ensure code readability, maintainability, and team collaboration.

## File and Directory Naming

### Directory Structure
```
media-vectorizer/
├── .kilocode/
│   └── rules/              # Project rules and conventions
├── src/
│   ├── processors/         # Media processing modules
│   ├── models/            # AI model wrappers
│   ├── database/          # Database connections and schemas
│   ├── api/               # FastAPI endpoints
│   ├── tasks/             # Celery task definitions
│   └── utils/             # Utility functions
├── config/                # Configuration files
├── docker/                # Docker configurations
├── scripts/               # Deployment and utility scripts
├── tests/                 # Unit and integration tests
└── docs/                  # Documentation
```

### File Naming Conventions

#### Python Files
- Use **snake_case** for all Python files
- Be descriptive and specific about functionality
- Examples:
  - `video_processor.py`
  - `clip_encoder.py`
  - `batch_processor.py`
  - `vector_database.py`

#### Configuration Files
- Use **kebab-case** for configuration files
- Include environment or purpose in name
- Examples:
  - `docker-compose.yml`
  - `celery-config.py`
  - `database-config.yaml`

#### Documentation Files
- Use **UPPERCASE** for root-level documentation
- Use **kebab-case** for subdirectory documentation
- Examples:
  - `README.md`
  - `ARCHITECTURE.md`
  - `IMPLEMENTATION_PLAN.md`
  - `.kilocode/rules/formatting-and-naming.md`

#### Test Files
- Prefix with `test_` followed by module name
- Mirror the source file structure
- Examples:
  - `test_video_processor.py`
  - `test_clip_encoder.py`
  - `test_api_endpoints.py`

## Python Code Formatting

### Code Style
- Follow **PEP 8** standards
- Use **Black** formatter with line length of 88 characters
- Use **isort** for import sorting
- Use **flake8** for linting

### Import Organization
```python
# Standard library imports
import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any

# Third-party imports
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine

# Local application imports
from src.models.clip_encoder import CLIPEncoder
from src.database.vector_db import VectorDatabase
from src.utils.logging import get_logger
```

### Class Naming
- Use **PascalCase** for class names
- Be descriptive about the class purpose
- Examples:
```python
class VideoProcessor:
    """Handles video file processing and frame extraction."""
    
class CLIPEncoder:
    """Wrapper for CLIP model encoding operations."""
    
class VectorDatabase:
    """Interface for vector database operations."""
```

### Function and Method Naming
- Use **snake_case** for functions and methods
- Use descriptive verbs that indicate action
- Examples:
```python
def extract_frames(video_path: str, output_dir: str) -> List[str]:
    """Extract frames from video at specified intervals."""
    
def encode_image(self, image_path: str) -> np.ndarray:
    """Generate CLIP embedding for image."""
    
def search_similar_vectors(self, query_embedding: np.ndarray) -> List[Dict]:
    """Search for similar vectors in the database."""
```

### Variable Naming
- Use **snake_case** for variables
- Be descriptive and avoid abbreviations
- Use meaningful names that indicate purpose
- Examples:
```python
# Good
frame_extraction_interval = 5
video_file_path = "/path/to/video.mp4"
embedding_dimensions = 512
processing_status = "completed"

# Avoid
interval = 5
path = "/path/to/video.mp4"
dims = 512
status = "completed"
```

### Constants
- Use **UPPER_SNAKE_CASE** for constants
- Group related constants together
- Examples:
```python
# Model configuration
DEFAULT_CLIP_MODEL = "ViT-B/32"
DEFAULT_SENTENCE_MODEL = "all-MiniLM-L6-v2"
MAX_BATCH_SIZE = 32

# Processing settings
FRAME_EXTRACTION_INTERVAL = 5
MAX_RETRY_ATTEMPTS = 3
DEFAULT_TIMEOUT = 300

# Database settings
DEFAULT_VECTOR_DIMENSION = 512
MAX_SEARCH_RESULTS = 100
```

## Database Naming Conventions

### Table Names
- Use **snake_case** for table names
- Use plural nouns for table names
- Be descriptive about table content
- Examples:
```sql
CREATE TABLE series (...)
CREATE TABLE episodes (...)
CREATE TABLE frames (...)
CREATE TABLE dialogue (...)
CREATE TABLE processing_jobs (...)
```

### Column Names
- Use **snake_case** for column names
- Be descriptive and specific
- Include units in name when applicable
- Examples:
```sql
-- Good
timestamp_ms INTEGER
file_size_bytes BIGINT
processing_status VARCHAR(50)
confidence_score FLOAT

-- Avoid
timestamp INTEGER
size BIGINT
status VARCHAR(50)
confidence FLOAT
```

### Index Names
- Prefix with `idx_`
- Include table name and column(s)
- Examples:
```sql
CREATE INDEX idx_episodes_series_id ON episodes(series_id);
CREATE INDEX idx_frames_timestamp_ms ON frames(timestamp_ms);
CREATE INDEX idx_dialogue_episode_id ON dialogue(episode_id);
```

## API Naming Conventions

### Endpoint Paths
- Use **kebab-case** for URL paths
- Use RESTful conventions
- Be descriptive about resource and action
- Examples:
```python
@app.post("/search/text")
@app.post("/search/image")
@app.get("/status/processing")
@app.get("/media/episodes/{episode_id}")
@app.post("/processing/start-batch")
```

### Request/Response Models
- Use **PascalCase** for Pydantic models
- Include purpose in model name
- Examples:
```python
class TextSearchRequest(BaseModel):
    query: str
    limit: int = 10
    series_filter: Optional[List[str]] = None

class SearchResult(BaseModel):
    id: str
    score: float
    episode_title: str
    timestamp_ms: int

class ProcessingStatus(BaseModel):
    total_episodes: int
    processed: int
    pending: int
    failed: int
```

## Configuration Naming

### Environment Variables
- Use **UPPER_SNAKE_CASE** for environment variables
- Group by category with prefixes
- Examples:
```bash
# Database configuration
DATABASE_URL=postgresql://user:pass@localhost/media_db
REDIS_URL=redis://localhost:6379

# Processing configuration
MEDIA_PATH=/path/to/media
FRAMES_PATH=/path/to/frames
FRAME_EXTRACTION_INTERVAL=5
BATCH_SIZE=32

# AI model configuration
CLIP_MODEL=ViT-B/32
SENTENCE_MODEL=all-MiniLM-L6-v2
DEVICE=cuda

# API configuration
API_HOST=0.0.0.0
API_PORT=8000
```

### Configuration File Structure
```python
# config/settings.py
class DatabaseConfig:
    url: str
    pool_size: int = 10
    max_overflow: int = 20

class ProcessingConfig:
    frame_interval: int = 5
    batch_size: int = 32
    max_workers: int = 4

class ModelConfig:
    clip_model: str = "ViT-B/32"
    sentence_model: str = "all-MiniLM-L6-v2"
    device: str = "cuda"
```

## Documentation Standards

### Docstring Format
Use Google-style docstrings for all functions and classes:

```python
def extract_frames(video_path: str, output_dir: str, interval: int = 5) -> List[str]:
    """Extract frames from video file at specified intervals.
    
    Args:
        video_path: Path to the input video file
        output_dir: Directory to save extracted frames
        interval: Interval between frame extractions in seconds
        
    Returns:
        List of paths to extracted frame images
        
    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If interval is not positive
        
    Example:
        >>> frames = extract_frames("/path/to/video.mp4", "/output", 5)
        >>> print(f"Extracted {len(frames)} frames")
    """
```

### Comment Standards
- Use `#` for single-line comments
- Use `"""` for multi-line comments and docstrings
- Explain **why**, not **what**
- Examples:
```python
# Calculate similarity threshold based on collection size
# Larger collections need higher thresholds to reduce noise
similarity_threshold = 0.8 if collection_size > 1000 else 0.7

# Batch processing to avoid memory issues with large datasets
for batch in chunk_list(embeddings, batch_size=32):
    process_embedding_batch(batch)
```

## Git Commit Conventions

### Commit Message Format
```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

### Commit Types
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

### Examples
```
feat(processors): add video frame extraction functionality

fix(database): resolve connection pool timeout issues

docs(api): update search endpoint documentation

refactor(models): optimize CLIP encoder memory usage

test(processors): add unit tests for subtitle extraction
```

## Error Handling Conventions

### Exception Naming
- Use descriptive exception names
- Inherit from appropriate base exceptions
- Examples:
```python
class MediaProcessingError(Exception):
    """Base exception for media processing errors."""

class VideoExtractionError(MediaProcessingError):
    """Raised when video frame extraction fails."""

class EmbeddingGenerationError(MediaProcessingError):
    """Raised when AI model embedding generation fails."""
```

### Error Messages
- Be specific and actionable
- Include relevant context
- Examples:
```python
# Good
raise VideoExtractionError(
    f"Failed to extract frames from {video_path}: "
    f"Video duration {duration}s is less than interval {interval}s"
)

# Avoid
raise VideoExtractionError("Extraction failed")
```

## Logging Conventions

### Logger Names
- Use module name for logger identification
- Examples:
```python
import logging

logger = logging.getLogger(__name__)
# Results in: src.processors.video_processor
```

### Log Levels and Messages
```python
# DEBUG: Detailed diagnostic information
logger.debug(f"Processing frame {frame_num}/{total_frames}")

# INFO: General information about program execution
logger.info(f"Started processing video: {video_path}")

# WARNING: Something unexpected happened but program continues
logger.warning(f"Frame {frame_num} appears to be corrupted, skipping")

# ERROR: Serious problem that prevented function from completing
logger.error(f"Failed to process video {video_path}: {str(e)}")

# CRITICAL: Very serious error that may cause program to abort
logger.critical(f"Database connection lost, cannot continue processing")
```

## Testing Conventions

### Test File Organization
```
tests/
├── unit/
│   ├── test_processors/
│   │   ├── test_video_processor.py
│   │   └── test_subtitle_processor.py
│   ├── test_models/
│   │   ├── test_clip_encoder.py
│   │   └── test_text_encoder.py
│   └── test_database/
│       └── test_vector_db.py
├── integration/
│   ├── test_processing_pipeline.py
│   └── test_api_endpoints.py
└── fixtures/
    ├── sample_video.mp4
    └── sample_subtitles.srt
```

### Test Function Naming
```python
def test_extract_frames_with_valid_video():
    """Test frame extraction with valid video file."""

def test_extract_frames_with_invalid_path():
    """Test frame extraction raises error with invalid path."""

def test_encode_image_returns_correct_dimensions():
    """Test CLIP encoder returns embedding with correct dimensions."""
```

This document serves as the foundation for consistent code quality and maintainability across the Media Vectorizer project. All contributors should follow these conventions to ensure a cohesive and professional codebase.