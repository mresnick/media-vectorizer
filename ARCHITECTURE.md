# Media Vectorizer - System Architecture

## Overview

Media Vectorizer is a sophisticated AI-driven media processing and search system that creates searchable vector embeddings from video content, subtitles, and metadata. The system is built around ChromaDB for vector storage with series-specific database isolation, and uses CLIP and Sentence Transformers for generating high-quality embeddings that enable semantic search across large media collections.

**Key Architecture Principles:**
- **Separate Databases**: Each series gets its own ChromaDB database to keep content organized
- **Offline Processing**: No external API dependencies for core functionality
- **ChromaDB-Only**: Simplified architecture focused on ChromaDB for vector storage
- **Resume Capability**: Processing markers enable resuming interrupted operations

## System Architecture

```mermaid
graph TB
    A[Media Files] --> B[CLI Interface]
    B --> C[Media Scanner]
    C --> D[Video Processor]
    C --> E[Subtitle Processor]
    
    D --> F[Frame Extraction]
    D --> G[Scene Detection]
    E --> H[Text Processing]
    
    F --> I[CLIP Encoder]
    G --> I
    H --> J[Text Encoder]
    
    I --> K[Model Manager]
    J --> K
    
    K --> L[Series-Specific Vector Databases]
    L --> M[ChromaDB Storage Per Series]
    L --> N[Processing Markers]
    
    B --> O[Search Interface]
    L --> O
    O --> P[Scene Context Search]
    O --> Q[Similarity Search]
```


## Core Components

### 1. CLI Interface ([`src/cli/cli.py`](src/cli/cli.py))

The command-line interface provides the primary user interaction point with comprehensive commands:

**Key Features:**
- **Process Command**: Media file processing with batch support and resume capability
- **Search Command**: Text and image-based similarity search with scene context
- **Status Command**: Processing status and database statistics
- **Progress Tracking**: Real-time progress bars and status reporting
- **Error Handling**: Comprehensive error handling with detailed feedback

**Architecture:**
```python
@click.group()
def cli():
    """Main CLI entry point with debug and config options"""

@cli.command()
def process(media_path, series_name, frame_interval, workers, resume):
    """Process media files to generate embeddings"""
    
@cli.command() 
def search(query, limit, series, search_type, scene_context):
    """Search through processed media"""
    
@cli.command()
def status():
    """Show processing status and statistics"""
```

### 2. Media Processing Pipeline

#### Video Processor ([`src/processors/video_processor.py`](src/processors/video_processor.py))

Handles video file processing with advanced frame extraction and scene detection integration:

**Core Capabilities:**
- **Frame Extraction**: Configurable interval-based frame extraction with intelligent filtering
- **Black Frame Detection**: Automatic detection and skipping of black frames
- **Scene Integration**: Optional integration with PySceneDetect for scene-aware processing
- **Metadata Extraction**: Comprehensive video metadata extraction using FFprobe
- **Format Support**: Wide range of video formats (MKV, MP4, AVI, MOV, WMV, FLV)

**Key Classes:**
```python
class VideoProcessor:
    def extract_frames(self, video_path, output_dir) -> List[FrameInfo]
    def extract_frames_with_scenes(self, video_path, output_dir) -> Tuple[List[FrameInfo], List[SceneInfo]]
    def extract_metadata(self, file_path) -> VideoMetadata
    def is_black_frame(self, frame) -> bool
```

#### Scene Detector ([`src/processors/scene_detector.py`](src/processors/scene_detector.py))

Advanced scene detection using PySceneDetect with intelligent scene boundary identification:

**Features:**
- **Content-Based Detection**: Analyzes frame content changes for scene boundaries
- **Threshold Detection**: Fade detection for scene transitions
- **Post-Processing**: Scene merging, splitting, and validation
- **Context Enrichment**: Enriches frames with scene context information

**Key Classes:**
```python
class SceneDetector:
    def detect_scenes(self, video_path, frames) -> List[SceneInfo]
    def get_scene_context(self, timestamp_ms, scenes) -> Optional[SceneInfo]
    def format_scene_reference(self, scene, episode_title, series_name) -> str

@dataclass
class SceneInfo:
    scene_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int
    frame_indices: List[int]
    representative_frame_index: int
```

#### Subtitle Processor ([`src/processors/subtitle_processor.py`](src/processors/subtitle_processor.py))

Comprehensive subtitle processing with speaker identification and text normalization:

**Capabilities:**
- **Format Support**: SRT, VTT, and other common subtitle formats
- **Embedded Extraction**: Extracts embedded subtitles from video files using FFmpeg
- **Speaker Identification**: Pattern-based speaker identification with confidence scoring
- **Text Cleaning**: Advanced text normalization and cleaning
- **Encoding Detection**: Automatic character encoding detection

**Key Classes:**
```python
class SubtitleProcessor:
    def parse_srt_file(self, file_path) -> List[DialogueEntry]
    def parse_vtt_file(self, file_path) -> List[DialogueEntry]
    def extract_embedded_subtitles(self, video_path, output_path) -> str
    def identify_speaker(self, text) -> Tuple[Optional[str], Optional[float]]

class DialogueEntry:
    start_time_ms: int
    end_time_ms: int
    text: str
    speaker: Optional[str]
```

#### Media Scanner ([`src/processors/media_scanner.py`](src/processors/media_scanner.py))

Intelligent media file discovery and metadata extraction:

**Features:**
- **Recursive Scanning**: Deep directory traversal with filtering
- **Format Detection**: Automatic media format identification
- **Metadata Extraction**: File metadata and video information extraction
- **Pattern Matching**: Series/episode detection from filenames and paths

### 3. AI Model Management

#### Model Manager ([`src/models/model_manager.py`](src/models/model_manager.py))

Centralized management of AI models with performance optimization:

**Key Features:**
- **Singleton Architecture**: Single instance for efficient resource management
- **Model Caching**: Intelligent caching with memory management
- **Performance Monitoring**: Comprehensive statistics and performance tracking
- **Device Management**: Automatic GPU/CPU selection and memory optimization
- **Memory Cleanup**: Automatic cleanup of least-used models

**Architecture:**
```python
class ModelManager:
    def get_clip_encoder(self, config: Optional[CLIPConfig] = None) -> CLIPEncoder
    def get_text_encoder(self, config: Optional[TextEncoderConfig] = None) -> TextEncoder
    def get_model_pair(self) -> Tuple[CLIPEncoder, TextEncoder]
    def clear_cache(self) -> None
    def get_performance_stats(self) -> Dict[str, Union[int, float]]
```

#### CLIP Encoder ([`src/models/clip_encoder.py`](src/models/clip_encoder.py))

OpenAI CLIP model wrapper for image and text embeddings:

**Capabilities:**
- **Image Encoding**: Single image and batch processing with caching
- **Text Encoding**: Text-to-embedding conversion with preprocessing
- **Similarity Calculation**: Cosine and dot product similarity metrics
- **Performance Optimization**: Mixed precision support, batch processing
- **Caching**: Intelligent embedding caching with size limits

#### Text Encoder ([`src/models/text_encoder.py`](src/models/text_encoder.py))

Sentence Transformers wrapper for semantic text embeddings:

**Features:**
- **Batch Processing**: Efficient batch text encoding
- **Text Preprocessing**: Advanced text cleaning and normalization
- **Long Text Handling**: Automatic text chunking with overlap
- **Semantic Search**: Built-in semantic search capabilities
- **Caching**: Embedding caching with performance monitoring

### 4. Vector Database Layer

#### Vector Database ([`src/database/vector_db.py`](src/database/vector_db.py))

ChromaDB-focused vector storage and search with comprehensive configuration:

**Core Features:**
- **Dual Collections**: Separate collections for image and text embeddings
- **Rich Metadata**: Comprehensive metadata storage with scene context
- **Similarity Search**: Advanced similarity search with filtering
- **Scene Context Search**: Scene-aware search grouping and context
- **Batch Operations**: Efficient batch insertion and search
- **Performance Monitoring**: Health checks and performance statistics

**Key Methods:**
```python
class VectorDatabase:
    def add_image_embedding(self, embedding, metadata, vector_id) -> str
    def add_text_embedding(self, embedding, metadata, text_content, vector_id) -> str
    def search_images(self, query_embedding, k, filters) -> List[Dict]
    def search_text(self, query_embedding, k, filters) -> List[Dict]
    def search_images_with_scene_context(self, query_embedding, k) -> List[Dict]
    def search_text_with_scene_context(self, query_embedding, k) -> List[Dict]
```

#### Vector Configuration ([`src/database/vector_config.py`](src/database/vector_config.py))

Comprehensive configuration system for ChromaDB with validation:

**Configuration Classes:**
- **VectorDatabaseConfig**: Main database configuration
- **ConnectionConfig**: Connection settings for local/remote ChromaDB
- **SearchConfig**: Search operation parameters
- **BatchConfig**: Batch processing settings
- **PerformanceConfig**: Performance optimization settings

#### Database Migrations ([`src/database/migrations.py`](src/database/migrations.py))

Robust database migration system for schema evolution:

**Features:**
- **Version Management**: Track and apply schema versions
- **Data Migration**: Safe data transformation during schema changes
- **Rollback Support**: Ability to rollback migrations if needed
- **Validation**: Pre and post-migration validation

### 5. Configuration Management

#### Settings ([`config/settings.py`](config/settings.py))

Centralized configuration management using Pydantic with environment variable support:

**Configuration Sections:**
```python
class Settings:
    processing: ProcessingConfig     # Media processing settings
    models: ModelConfig             # AI model configuration
    vector_db: VectorDatabaseConfig # Database settings
    logging: LoggingConfig          # Logging configuration
    security: SecurityConfig        # Security settings
```

**Key Features:**
- **Environment Variables**: Full environment variable support
- **Validation**: Pydantic-based validation with descriptive errors
- **Path Management**: Automatic directory creation and validation
- **Type Safety**: Strong typing with runtime validation

## Data Flow Architecture

### 1. Media Processing Flow

```mermaid
sequenceDiagram
    participant CLI
    participant Scanner as Media Scanner
    participant VideoProc as Video Processor
    participant SceneDetect as Scene Detector
    participant SubProc as Subtitle Processor
    participant ModelMgr as Model Manager
    participant VectorDB as Vector Database

    CLI->>Scanner: scan_directory(media_path)
    Scanner-->>CLI: List[MediaFile]
    
    loop For each media file
        CLI->>VideoProc: extract_frames_with_scenes(video_path)
        VideoProc->>SceneDetect: detect_scenes(video_path)
        SceneDetect-->>VideoProc: List[SceneInfo]
        VideoProc-->>CLI: Tuple[List[FrameInfo], List[SceneInfo]]
        
        CLI->>SubProc: process_subtitle_file(video_path)
        SubProc-->>CLI: List[DialogueEntry]
        
        CLI->>ModelMgr: get_clip_encoder()
        CLI->>ModelMgr: get_text_encoder()
        
        loop For each frame
            CLI->>ModelMgr: encode_image(frame_path)
            ModelMgr-->>CLI: embedding
            CLI->>VectorDB: add_image_embedding(embedding, metadata)
        end
        
        loop For each dialogue
            CLI->>ModelMgr: encode_text(dialogue.text)
            ModelMgr-->>CLI: embedding
            CLI->>VectorDB: add_text_embedding(embedding, metadata, text)
        end
    end
```

### 2. Search Flow

```mermaid
sequenceDiagram
    participant CLI
    participant ModelMgr as Model Manager
    participant VectorDB as Vector Database
    participant ChromaDB

    CLI->>ModelMgr: encode_text(query) or encode_image(query)
    ModelMgr-->>CLI: query_embedding
    
    alt Scene Context Search
        CLI->>VectorDB: search_with_scene_context(query_embedding)
        VectorDB->>ChromaDB: query(embedding, filters)
        ChromaDB-->>VectorDB: raw_results
        VectorDB->>VectorDB: group_by_scene(results)
        VectorDB-->>CLI: List[SceneGroup]
    else Regular Search
        CLI->>VectorDB: search_text/search_images(query_embedding)
        VectorDB->>ChromaDB: query(embedding, filters)
        ChromaDB-->>VectorDB: raw_results
        VectorDB-->>CLI: List[SearchResult]
    end
    
    CLI->>CLI: format_and_display_results()
```

## Database Schema

### ChromaDB Collections (Series-Specific)

Each series maintains its own ChromaDB database with two collections:

#### Image Collection (`images`)
```python
{
    "embeddings": np.ndarray,  # CLIP image embeddings (512-dim)
    "metadatas": {
        "series_name": str,
        "episode_title": str,
        "file_path": str,
        "timestamp_ms": int,
        "frame_path": str,
        "type": str,              # Always "frame"
        "season": Optional[int],
        "episode": Optional[int],
        "year": Optional[int],
        "file_hash": str,
        # Video metadata
        "duration_ms": int,
        "width": int,
        "height": int,
        "fps": float,
        "codec": str,
        # Scene context (if available)
        "scene_id": Optional[str],
        "scene_start_ms": Optional[int],
        "scene_end_ms": Optional[int],
        "scene_duration_ms": Optional[int],
        "scene_type": Optional[str],
        "scene_confidence": Optional[float],
        "is_scene_representative": Optional[bool]
    },
    "ids": List[str]  # Unique vector IDs (format: frame_{filename}_{timestamp_ms})
}
```

#### Text Collection (`text`)
```python
{
    "embeddings": np.ndarray,  # Text embeddings (384-dim)
    "metadatas": {
        "series_name": str,
        "episode_title": str,
        "file_path": str,
        "type": str,              # Always "dialogue"
        "start_time_ms": int,
        "end_time_ms": int,
        "speaker": str,           # Default "Unknown" if not detected
        "text_content": str,
        "season": Optional[int],
        "episode": Optional[int],
        "year": Optional[int],
        "file_hash": str,
        # Video metadata
        "duration_ms": int,
        "width": int,
        "height": int,
        "fps": float,
        "codec": str
    },
    "documents": List[str],    # Original text content
    "ids": List[str]          # Unique vector IDs (format: dialogue_{filename}_{start_time_ms})
}
```

### Processing Markers

The system uses filesystem markers for tracking processing status:

```
{media_path}/.processing_markers/
├── {filename}_{hash}.completed
├── {filename}_{hash}.processing
├── {filename}_{hash}.failed
```

## Performance Architecture

### 1. Model Performance

**CLIP Encoder Optimizations:**
- Mixed precision (FP16) support for CUDA
- Batch processing with configurable batch sizes
- Embedding caching with LRU eviction
- Memory-efficient model loading

**Text Encoder Optimizations:**
- Batch text processing with cache integration
- Long text chunking with overlap
- Preprocessing pipeline optimization
- Memory-efficient sentence transformers

### 2. Database Performance

**ChromaDB Optimizations:**
- Efficient vector indexing with HNSW
- Metadata filtering at query time
- Batch insertion with size optimization
- Connection pooling and retry logic

**Search Optimizations:**
- Configurable similarity thresholds
- Result pagination and limiting
- Metadata-based filtering
- Scene context grouping

### 3. Processing Performance

**Parallel Processing:**
- Multi-worker frame extraction
- Concurrent model inference where possible
- Batch operations for efficiency
- Progress tracking and resume capability

## Error Handling Architecture

### Exception Hierarchy
```python
# Base exceptions
class VideoProcessingError(Exception)
class VideoExtractionError(VideoProcessingError)
class VideoFormatError(VideoProcessingError)
class ProcessingTimeoutError(VideoProcessingError)
class InsufficientResourcesError(VideoProcessingError)

class VectorDatabaseError(Exception)
class CollectionNotFoundError(VectorDatabaseError)
class EmbeddingDimensionError(VectorDatabaseError)

class ModelManagerError(Exception)
```

### Error Recovery
- Automatic retry with exponential backoff
- Graceful degradation for non-critical failures
- Comprehensive logging with error context
- Processing resume capability after failures

## Security Architecture

### Data Protection
- Local-only processing (no cloud uploads)
- Secure file permissions for databases
- Optional encryption for sensitive metadata
- Input validation and sanitization

### Resource Management
- Memory limit enforcement
- Processing timeout controls
- Resource cleanup and garbage collection
- Safe temporary file handling

## Deployment Architecture

### Local Development
```bash
# Direct Python execution
python main.py process /path/to/media --series-name "Series Name"
python main.py search "query text" --series "Series Name"
python main.py status
python main.py list-series
```

### Docker Deployment
```yaml
version: '3.8'
services:
  media-vectorizer:
    build: .
    environment:
      - CHROMA_PERSIST_DIRECTORY=/app/chroma
      - MEDIA_PATH=/app/media
      - FRAMES_PATH=/app/frames
    volumes:
      - ./media:/app/media:ro
      - ./chroma:/app/chroma  # Series databases stored here
      - ./frames:/app/frames
    command: ["python", "main.py", "--help"]
```

### Series Database Structure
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

### Production Considerations
- **Scalability**: Horizontal scaling through Docker containers
- **Storage**: Persistent volume mounting for databases and frames
- **Monitoring**: Health checks and performance monitoring
- **Backup**: Regular backup of ChromaDB and processed data

## Extension Points

### 1. New Media Processors
- Implement `MediaProcessor` interface
- Register with processing pipeline
- Add configuration support

### 2. Additional AI Models
- Extend `ModelManager` with new model types
- Implement encoder interfaces
- Add configuration classes

### 3. Database Backends
- Implement `VectorDatabase` interface
- Add configuration schemas
- Maintain compatibility with existing data

### 4. Search Capabilities
- Extend search filters and ranking
- Add new similarity metrics
- Implement custom search algorithms

This architecture provides a solid foundation for AI-driven media search with excellent performance, comprehensive error handling, and extensive customization capabilities.