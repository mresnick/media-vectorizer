# ChromaDB Integration Guide

## Overview

The Media Vectorizer uses ChromaDB as its vector database backend for storing and searching embeddings with **series isolation**. Each series gets its own ChromaDB database for complete data separation. This guide covers the current implementation, configuration, usage patterns, and best practices.

## Current Architecture

### Why ChromaDB?

- **Embedded Database**: Runs in-process without external services
- **Persistence**: Supports both in-memory and persistent storage
- **Metadata Filtering**: Rich metadata support for complex queries
- **Performance**: Fast similarity search with HNSW algorithm
- **Series Isolation**: Complete data separation between series
- **Scene Context**: Integrated scene detection and grouping capabilities
- **Developer Friendly**: Simple API with excellent Python support

### Installation

ChromaDB is included in the project dependencies:

```bash
pip install chromadb>=0.4.0
```

## Database Architecture

### Series Isolation Structure

```
./chroma/
├── Series_A/
│   ├── chroma.sqlite3
│   └── [ChromaDB files]
├── Series_B/
│   ├── chroma.sqlite3
│   └── [ChromaDB files]
└── Series_C/
    ├── chroma.sqlite3
    └── [ChromaDB files]
```

### Core Components

#### 1. VectorDatabase Class

The main integration is in [`src/database/vector_db.py`](../src/database/vector_db.py):

```python
from src.database.vector_db import VectorDatabase
from src.database.vector_config import create_default_config

# Initialize with configuration
config = create_default_config("./chroma")
vector_db = VectorDatabase(config)
vector_db.initialize()
```

#### 2. Configuration System

Comprehensive configuration in [`src/database/vector_config.py`](../src/database/vector_config.py):

```python
from src.database.vector_config import (
    VectorDatabaseConfig,
    create_default_config,
    create_remote_config,
    CollectionType,
    DistanceMetric
)

# Local configuration
config = create_default_config("./chroma")

# Remote configuration
remote_config = create_remote_config(
    host="localhost",
    port=8000,
    persist_directory="./cache"
)
```

#### 3. Collection Types

The system supports two main collection types:

```python
from src.database.vector_config import CollectionType

# Image embeddings (CLIP)
CollectionType.IMAGE    # "media_images" - 512 dimensions

# Text embeddings (Sentence Transformers) 
CollectionType.TEXT     # "media_text" - 384 dimensions
```

## Configuration

### VectorDatabaseConfig Structure

```python
class VectorDatabaseConfig(BaseModel):
    connection: ConnectionConfig        # Database connection settings
    image_collection: ImageCollectionConfig  # Image embedding settings
    text_collection: TextCollectionConfig    # Text embedding settings
    search: SearchConfig               # Search parameters
    batch: BatchConfig                 # Batch operation settings
    performance: PerformanceConfig     # Performance optimization
```

### Connection Configuration

```python
class ConnectionConfig(BaseModel):
    persist_directory: Path            # Local storage path
    host: Optional[str] = None         # Remote host (optional)
    port: Optional[int] = None         # Remote port (optional)
    auth_token: Optional[str] = None   # Authentication token
    ssl_enabled: bool = False          # SSL for remote connections
    connection_timeout: int = 30       # Connection timeout
    max_retries: int = 3              # Retry attempts
```

### Environment Variables

```bash
# .env file
CHROMA_PERSIST_DIRECTORY=./chroma
CHROMA_HOST=localhost                  # Optional for remote
CHROMA_PORT=8000                      # Optional for remote
CHROMA_AUTH_TOKEN=your_token_here     # Optional for remote
CHROMA_SSL_ENABLED=false              # Optional for remote
```

### Collection Schemas

#### Image Collection Metadata

```python
image_metadata = {
    # Basic information
    "series_name": "Breaking Bad",
    "episode_title": "Pilot", 
    "file_path": "/media/Breaking_Bad_S01E01.mkv",
    "timestamp_ms": 12345,
    "frame_path": "/frames/Breaking_Bad_S01E01_12345.jpg",
    "type": "frame",
    
    # Episode metadata
    "season": 1,
    "episode": 1,
    "year": 2008,
    "file_hash": "abc123def456",
    
    # Video metadata
    "duration_ms": 2880000,
    "width": 1920,
    "height": 1080,
    "fps": 23.976,
    "codec": "h264",
    
    # Scene context (NEW)
    "scene_id": "scene_001",
    "scene_start_ms": 10000,
    "scene_end_ms": 25000,
    "scene_duration_ms": 15000,
    "scene_type": "dialogue",
    "scene_confidence": 0.95,
    "is_scene_representative": True
}
```

#### Text Collection Metadata

```python
text_metadata = {
    # Basic information
    "series_name": "Breaking Bad",
    "episode_title": "Pilot",
    "file_path": "/media/Breaking_Bad_S01E01.mkv",
    "type": "dialogue",
    
    # Timing information
    "start_time_ms": 12345,
    "end_time_ms": 15678,
    "text_content": "I am the one who knocks!",
    "speaker": "Walter White",
    
    # Episode metadata
    "season": 1,
    "episode": 1,
    "year": 2008,
    "file_hash": "abc123def456",
    
    # Video metadata
    "duration_ms": 2880000,
    "width": 1920,
    "height": 1080,
    "fps": 23.976,
    "codec": "h264"
}
```

## Usage Patterns

### 1. Database Initialization

```python
from src.database.vector_db import VectorDatabase
from src.database.vector_config import create_default_config

# Initialize database
config = create_default_config("./chroma/series_name")
vector_db = VectorDatabase(config)
vector_db.initialize()

# Check health
health = vector_db.health_check()
print(f"Status: {health['status']}")
```

### 2. Storing Embeddings

#### Store Image Embedding

```python
import numpy as np

# Generate or load embedding
embedding = np.random.rand(512)  # CLIP embedding

# Metadata with scene context
metadata = {
    "series_name": "Example Series",
    "episode_title": "Episode 1",
    "timestamp_ms": 5000,
    "frame_path": "/frames/example_5000.jpg",
    "scene_id": "scene_001",
    "scene_start_ms": 4000,
    "scene_end_ms": 8000,
    "scene_confidence": 0.92
}

# Store embedding
vector_id = vector_db.add_image_embedding(
    embedding=embedding,
    metadata=metadata,
    vector_id="frame_example_5000"  # Optional custom ID
)
```

#### Store Text Embedding

```python
# Generate or load text embedding
text_embedding = np.random.rand(384)  # Sentence transformer embedding

# Text metadata
text_metadata = {
    "series_name": "Example Series",
    "episode_title": "Episode 1",
    "start_time_ms": 5000,
    "end_time_ms": 7500,
    "speaker": "Character Name",
    "text_content": "This is the dialogue text"
}

# Store text embedding
vector_id = vector_db.add_text_embedding(
    embedding=text_embedding,
    metadata=text_metadata,
    text_content="This is the dialogue text",
    vector_id="dialogue_example_5000"
)
```

### 3. Searching

#### Basic Search

```python
# Text search
query_embedding = np.random.rand(384)
results = vector_db.search_text(
    query_embedding=query_embedding,
    k=10,
    similarity_threshold=0.7
)

# Image search
query_embedding = np.random.rand(512)
results = vector_db.search_images(
    query_embedding=query_embedding,
    k=10,
    similarity_threshold=0.7
)
```

#### Search with Metadata Filters

```python
# Filter by episode
filters = {
    "season": 1,
    "episode": {"$lte": 5}  # First 5 episodes
}

results = vector_db.search_text(
    query_embedding=query_embedding,
    k=20,
    filters=filters
)

# Filter by scene type
scene_filters = {
    "scene_type": "action",
    "scene_confidence": {"$gte": 0.8}
}

results = vector_db.search_images(
    query_embedding=query_embedding,
    k=15,
    filters=scene_filters
)
```

#### Scene Context Search (NEW)

```python
# Search with scene grouping
scene_results = vector_db.search_images_with_scene_context(
    query_embedding=query_embedding,
    k=10,
    group_by_scene=True,
    similarity_threshold=0.75
)

# Results are grouped by scene
for scene_group in scene_results:
    print(f"Scene: {scene_group['scene_id']}")
    print(f"Best match: {scene_group['best_similarity']:.3f}")
    print(f"Matches in scene: {len(scene_group['results'])}")
    print(f"Duration: {scene_group['scene_duration_ms']/1000:.1f}s")
```

### 4. Database Statistics

```python
from src.database.vector_config import CollectionType

# Get collection statistics
image_stats = vector_db.get_collection_stats(CollectionType.IMAGE)
text_stats = vector_db.get_collection_stats(CollectionType.TEXT)

print(f"Images: {image_stats['count']}")
print(f"Text: {text_stats['count']}")

# Health check
health = vector_db.health_check()
print(f"Connection: {health['connection']}")
print(f"Collections: {health['collections']}")
```

## CLI Usage

### Processing Media Files

```bash
# Process media with series isolation
python main.py process /path/to/media --series-name "Breaking Bad" --frame-interval 5

# Resume processing
python main.py process /path/to/media --series-name "Breaking Bad" --resume

# Multiple workers
python main.py process /path/to/media --series-name "Breaking Bad" --workers 4
```

### Searching

```bash
# Text search (required series specification)
python main.py search "memorable quote" --series "Breaking Bad" --limit 10

# Image search
python main.py search "/path/to/image.jpg" --type image --series "Breaking Bad"

# Scene context search
python main.py search "action sequence" --series "Breaking Bad" --scene-context --limit 5
```

### Database Management

```bash
# List all series databases
python main.py list-series

# Check status
python main.py status --series "Breaking Bad"

# Overall status
python main.py status
```

## Advanced Features

### 1. Scene Detection Integration

```python
# Search results are automatically enriched with scene context
results = vector_db.search_images_with_scene_context(
    query_embedding=embedding,
    k=10,
    group_by_scene=True
)

# Each result includes scene metadata
for scene in results:
    scene_info = {
        'id': scene['scene_id'],
        'start': scene['scene_start_ms'],
        'end': scene['scene_end_ms'], 
        'type': scene['scene_type'],
        'confidence': scene['scene_confidence']
    }
```

### 2. Batch Operations

```python
# Batch configuration
config = create_default_config("./chroma")
config.batch.insert_batch_size = 500  # Larger batches
config.batch.max_concurrent_operations = 8  # More parallelism

vector_db = VectorDatabase(config)
vector_db.initialize()
```

### 3. Performance Tuning

```python
# Performance configuration
config.performance.memory_limit_mb = 2048  # Limit memory usage
config.performance.cache_size = 5000  # Larger cache
config.performance.enable_parallel_processing = True

# Search configuration
config.search.default_k = 20
config.search.max_k = 500
config.search.similarity_threshold = 0.8
```

### 4. Remote ChromaDB

```python
# Connect to remote ChromaDB server
remote_config = create_remote_config(
    host="chromadb.example.com",
    port=8000,
    persist_directory="./local_cache",
    auth_token="your-auth-token",
    ssl_enabled=True
)

vector_db = VectorDatabase(remote_config)
vector_db.initialize()
```

## Error Handling

### Exception Hierarchy

```python
from src.database.vector_db import (
    VectorDatabaseError,          # Base exception
    CollectionNotFoundError,      # Collection doesn't exist
    EmbeddingDimensionError       # Wrong embedding dimensions
)

try:
    vector_db.add_image_embedding(wrong_dimension_embedding, metadata)
except EmbeddingDimensionError as e:
    print(f"Dimension error: {e}")
except VectorDatabaseError as e:
    print(f"Database error: {e}")
```

### Health Monitoring

```python
# Regular health checks
health = vector_db.health_check()
if health['status'] != 'healthy':
    print(f"Database issue: {health['error']}")
    
# Check specific collections
if 'error' in health['collections']['media_images']:
    print("Image collection has issues")
```

## Best Practices

### 1. ID Generation

Generate deterministic IDs for deduplication:

```python
def generate_frame_id(episode_stem: str, timestamp_ms: int) -> str:
    """Generate unique ID for frame."""
    return f"frame_{episode_stem}_{timestamp_ms}"

def generate_dialogue_id(episode_stem: str, start_ms: int) -> str:
    """Generate unique ID for dialogue entry."""
    return f"dialogue_{episode_stem}_{start_ms}"
```

### 2. Metadata Validation

```python
# ChromaDB only accepts specific types
def validate_metadata(metadata: dict) -> dict:
    """Clean metadata for ChromaDB compatibility."""
    cleaned = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)  # Convert to string
    return cleaned
```

### 3. Embedding Normalization

```python
import numpy as np

def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Normalize embedding to unit length for cosine similarity."""
    norm = np.linalg.norm(embedding)
    if norm > 0:
        return embedding / norm
    return embedding
```

### 4. Series Path Safety

```python
import re

def sanitize_series_name(name: str) -> str:
    """Sanitize series name for Windows path compatibility."""
    # Remove invalid characters
    sanitized = re.sub(r'[<>:"|?*\\/]', '_', name)
    sanitized = sanitized.strip(' .')
    sanitized = re.sub(r'_+', '_', sanitized)
    return sanitized or "Unknown"
```

## Performance Optimization

### 1. Batch Sizes

```python
# Optimal batch sizes
config.batch.insert_batch_size = 500       # For insertion
config.batch.search_batch_size = 50        # For searches
config.batch.max_concurrent_operations = 4  # Concurrent ops
```

### 2. HNSW Parameters

ChromaDB uses HNSW algorithm - configure for your needs:

```python
# Collection creation with custom HNSW settings
# (These are set automatically by the VectorDatabase class)
collection_metadata = {
    "hnsw:space": "cosine",           # Distance metric
    "hnsw:construction_ef": 200,      # Index construction quality
    "hnsw:search_ef": 100            # Search quality
}
```

### 3. Memory Management

```python
# Limit memory usage
config.performance.memory_limit_mb = 1024  # 1GB limit
config.performance.cache_size = 1000       # Query cache size
```

## Troubleshooting

### Common Issues

1. **Embedding Dimension Mismatch**
   ```python
   # Ensure correct dimensions
   # CLIP ViT-B/32: 512 dimensions
   # all-MiniLM-L6-v2: 384 dimensions
   ```

2. **Series Database Not Found**
   ```bash
   # List available series
   python main.py list-series
   
   # Check if series was processed
   python main.py status --series "Your Series"
   ```

3. **ChromaDB Connection Issues**
   ```python
   # Check health
   health = vector_db.health_check()
   print(health['status'])
   
   # Verify paths exist
   config.connection.persist_directory.mkdir(parents=True, exist_ok=True)
   ```

4. **Search Returns No Results**
   ```python
   # Check collection counts
   stats = vector_db.get_collection_stats(CollectionType.TEXT)
   print(f"Total documents: {stats['count']}")
   
   # Lower similarity threshold
   results = vector_db.search_text(embedding, similarity_threshold=0.5)
   ```

### Debugging Tools

```bash
# Dump ChromaDB contents
python scripts/dump_chromadb.py --chroma-path ./chroma/series_name --limit 10

# Analyze scenes
python scripts/dump_chromadb.py --chroma-path ./chroma/series_name

# Check specific collection
python scripts/dump_chromadb.py --collection media_images --limit 5
```

## Migration from Older Versions

If you have an older version of the Media Vectorizer, the database format has changed significantly:

1. **New Configuration System**: Update your configuration to use `VectorDatabaseConfig`
2. **Series Isolation**: Each series now has its own database directory
3. **Scene Detection**: New metadata fields for scene context
4. **CLI Changes**: Commands now require `--series` parameter

## Future Enhancements

1. **Distributed ChromaDB**: Support for ChromaDB server mode
2. **Custom Distance Metrics**: Beyond cosine similarity
3. **Hybrid Search**: Combining vector and full-text search
4. **Real-time Updates**: Live embedding updates
5. **Multi-modal Search**: Combined image and text queries

## Resources

- [ChromaDB Documentation](https://docs.trychroma.com/)
- [ChromaDB Python API](https://docs.trychroma.com/reference/Client)
- [HNSW Algorithm Paper](https://arxiv.org/abs/1603.09320)
- [Current Implementation](../src/database/vector_db.py)
- [Configuration Options](../src/database/vector_config.py)
- [Scene Detection Guide](./SCENE_DETECTION_GUIDE.md)

This guide covers the complete ChromaDB integration as implemented in the current Media Vectorizer architecture. Follow these patterns for optimal performance and maintainability.
