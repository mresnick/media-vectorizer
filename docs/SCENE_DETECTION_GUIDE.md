# Scene Detection Guide

## Overview

The Media Vectorizer now includes automatic scene detection capabilities that enhance search results by providing meaningful scene context instead of isolated frame references. This transforms search results from "Frame at 5:30" to "Bridge Conference Scene (5:15-8:45)".

## Features

- **Automatic Scene Boundary Detection**: Uses PySceneDetect library for robust scene detection
- **Scene-Aware Search**: Group search results by scene context
- **Enhanced Metadata**: Enriches embeddings with scene information
- **Configurable Algorithms**: Support for content-based and threshold-based detection
- **Fallback Handling**: Graceful degradation when scene detection fails

## Installation

Scene detection requires the PySceneDetect library:

```bash
pip install scenedetect[opencv]
```

This is automatically included when installing from `requirements.txt`.

## Configuration

### Video Processing Configuration

Scene detection settings are configured in the `VideoConfig` class:

```python
# In src/processors/config.py
class VideoConfig(BaseModel):
    # Scene detection settings
    enable_scene_detection: bool = True
    scene_detection_method: str = "content"  # "content" or "threshold"
    scene_content_threshold: float = 30.0
    min_scene_duration_seconds: float = 2.0
```

### Configuration Options

| Setting | Default | Description |
|---------|---------|-------------|
| `enable_scene_detection` | `True` | Enable/disable automatic scene detection |
| `scene_detection_method` | `"content"` | Detection algorithm: `"content"` or `"threshold"` |
| `scene_content_threshold` | `30.0` | Sensitivity for content-based detection (lower = more sensitive) |
| `min_scene_duration_seconds` | `2.0` | Minimum scene length to avoid micro-scenes |

### Advanced Configuration

For fine-tuning, you can modify the `SceneDetectionConfig` class:

```python
class SceneDetectionConfig:
    # Content detection settings
    content_threshold: float = 30.0
    min_scene_length_seconds: float = 1.0
    
    # Threshold detection settings
    threshold_value: float = 12.0
    
    # Post-processing
    merge_short_scenes: bool = True
    max_scene_duration_seconds: float = 600.0  # 10 minutes
```

## Usage

### Processing Videos with Scene Detection

Scene detection is automatically enabled during video processing:

```bash
# Process videos with scene detection (default)
python main.py process /path/to/videos --series-name "My Series"

# Scene detection will run automatically and enrich the metadata
```

### Scene-Aware Search

Use the `--scene-context` flag to group search results by scene:

```bash
# Regular search (frame-level results)
python main.py search "bridge scene"

# Scene-aware search (grouped by scenes)
python main.py search "bridge scene" --scene-context
```

### Search Result Formats

**Without Scene Context:**
```
Result 1:
  Score: 0.876
  Series: Star Trek TNG
  Episode: The Best of Both Worlds
  Timestamp: 330.5s
  Content: Captain, we're receiving a transmission...
```

**With Scene Context:**
```
Scene 1:
  Score: 0.876
  Series: Star Trek TNG
  Episode: The Best of Both Worlds
  Scene: Bridge Scene (5:15-8:45)
  Duration: 210.0s
  Matches: 3
  Top match: Captain, we're receiving a transmission...
```

## Scene Detection Methods

### Content-Based Detection (Recommended)

Uses frame-to-frame content analysis to detect scene changes:

- **Pros**: Most accurate for typical video content
- **Cons**: More computationally intensive
- **Best for**: TV shows, movies, general video content

```python
config.scene_detection_method = "content"
config.scene_content_threshold = 30.0  # Lower = more sensitive
```

### Threshold-Based Detection

Uses fade/dissolve detection:

- **Pros**: Fast, good for fade transitions
- **Cons**: May miss hard cuts
- **Best for**: Content with fade transitions

```python
config.scene_detection_method = "threshold"
config.threshold_value = 12.0  # Lower = more sensitive
```

## Metadata Schema

Scene detection enriches frame and text embeddings with additional metadata:

```python
enhanced_metadata = {
    # Original metadata
    "series_name": "Star Trek TNG",
    "episode_title": "The Best of Both Worlds",
    "timestamp_ms": 330500,
    
    # Scene context (added by scene detection)
    "scene_id": "scene_2",
    "scene_start_ms": 315000,
    "scene_end_ms": 525000,
    "scene_duration_ms": 210000,
    "scene_type": None,  # Optional scene classification
    "scene_confidence": 0.95,
    "is_scene_representative": False  # True for representative frames
}
```

## API Integration

### Using Scene Detection in Code

```python
from src.processors.video_processor import VideoProcessor
from src.processors.scene_detector import SceneDetector

# Initialize with scene detection enabled
video_processor = VideoProcessor()

# Extract frames and detect scenes
frames, scenes = video_processor.extract_frames_with_scenes(
    video_path="/path/to/video.mp4",
    output_dir="/path/to/frames"
)

# Enrich frames with scene context
enriched_frames = video_processor.enrich_frames_with_scene_context(frames, scenes)
```

### Scene-Aware Database Queries

```python
from src.database.vector_db import VectorDatabase

vector_db = VectorDatabase()

# Regular search
results = vector_db.search_text(query_embedding, k=10)

# Scene-grouped search
scene_results = vector_db.search_text_with_scene_context(
    query_embedding, k=10, group_by_scene=True
)
```

## Performance Considerations

### Processing Time

Scene detection adds approximately 10-20% to processing time:

- **Content detection**: ~15-20% overhead
- **Threshold detection**: ~5-10% overhead
- **Fallback mode**: Minimal overhead

### Memory Usage

Scene detection requires minimal additional memory:

- PySceneDetect: ~50-100MB peak usage
- Scene metadata: ~1KB per scene

### Storage Impact

Scene metadata adds minimal storage overhead:

- ~50-100 bytes per frame embedding
- No additional vector storage required

## Troubleshooting

### Scene Detection Not Working

1. **Check PySceneDetect Installation**:
   ```bash
   pip install scenedetect[opencv]
   ```

2. **Verify Configuration**:
   ```python
   config.enable_scene_detection = True
   ```

3. **Check Logs**:
   ```
   Scene detection enabled
   Starting scene detection...
   Detected 15 scenes
   ```

### Poor Scene Detection Quality

1. **Adjust Sensitivity**:
   ```python
   # More sensitive (more scenes)
   config.scene_content_threshold = 20.0
   
   # Less sensitive (fewer scenes)
   config.scene_content_threshold = 40.0
   ```

2. **Try Different Method**:
   ```python
   # Switch from content to threshold
   config.scene_detection_method = "threshold"
   ```

3. **Adjust Minimum Duration**:
   ```python
   # Allow shorter scenes
   config.min_scene_duration_seconds = 1.0
   ```

### Fallback Mode

When PySceneDetect fails, the system falls back to:

1. Single scene covering entire video
2. Frame-level processing continues normally
3. Warning logged but processing continues

## Best Practices

### Configuration Tuning

1. **Start with Defaults**: The default settings work well for most content
2. **Test with Sample Content**: Process a few episodes to evaluate scene quality
3. **Adjust Gradually**: Make small threshold adjustments (±5-10)

### Content-Specific Settings

| Content Type | Method | Threshold | Min Duration |
|--------------|--------|-----------|--------------|
| TV Shows | content | 25-35 | 2-3s |
| Movies | content | 30-40 | 3-5s |
| Animation | content | 20-30 | 1-2s |
| News/Sports | threshold | 15-20 | 1-2s |

### Search Optimization

1. **Use Scene Context** for exploratory searches
2. **Use Frame-Level** for precise timestamp searches
3. **Combine Both** for comprehensive coverage

## Migration Guide

### Existing Installations

Scene detection is backward compatible:

1. **Install PySceneDetect**: `pip install scenedetect[opencv]`
2. **Update Configuration**: Add scene detection settings
3. **Re-process Content**: Existing content will work but won't have scene context
4. **Process New Content**: New content will automatically include scene detection

### Gradual Rollout

1. **Test Environment**: Enable on subset of content
2. **Validate Results**: Check scene quality and search improvements
3. **Production Rollout**: Enable for all content processing

## Future Enhancements

Planned improvements include:

- **Scene Classification**: Automatic scene type detection (dialogue, action, etc.)
- **Character Recognition**: Scene context based on character presence
- **Audio-Based Detection**: Incorporate audio cues for scene boundaries
- **Machine Learning**: Custom models trained on specific content types
- **Real-time Processing**: Live scene detection for streaming content

## Support

For issues or questions:

1. Check the troubleshooting section above
2. Review logs for error messages
3. Test with different configuration settings
4. Ensure PySceneDetect is properly installed