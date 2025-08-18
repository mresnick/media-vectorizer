# System Requirements and Costs

## Overview

This document outlines the hardware requirements, software dependencies, and estimated processing costs for the Media Vectorizer project. The system is optimized for offline processing of video content with AI-powered semantic search capabilities.

## Hardware Requirements

### Minimum Requirements

- **CPU**: 4-core processor (Intel i5/AMD Ryzen 5 equivalent)
- **RAM**: 8GB minimum (16GB recommended)
- **Storage**: 20GB free space + storage for processed frames
- **GPU**: Optional (CPU-only processing supported)

### Recommended Requirements

- **CPU**: 8+ core processor (Intel i7/AMD Ryzen 7 or better)
- **RAM**: 16GB+ (32GB for large collections)
- **Storage**: SSD with 100GB+ free space
- **GPU**: NVIDIA GPU with 6GB+ VRAM (RTX 3060 or better)

### Enterprise/Heavy Usage

- **CPU**: 16+ cores (Intel Xeon/AMD Threadripper)
- **RAM**: 64GB+
- **Storage**: NVMe SSD with 500GB+ free space
- **GPU**: High-end NVIDIA GPU (RTX 4080/4090 or A6000)

## Software Dependencies

### Core Requirements

- **Python**: 3.9-3.12 (3.12 recommended)
- **FFmpeg**: Required for video processing
- **Operating System**: Windows 10/11, Ubuntu 20.04+, macOS 10.15+

### Python Libraries

Key dependencies and their purposes:

- **PyTorch**: AI model framework (~1.5GB)
- **OpenCV**: Video processing (~200MB)
- **ChromaDB**: Vector database (~100MB)
- **Transformers/CLIP**: AI models (~500MB-2GB depending on variants)
- **Sentence-Transformers**: Text embedding models (~400MB)
- **PySceneDetect**: Scene detection (~50MB)

### Total Installation Size

- **Base Installation**: ~3-5GB
- **AI Models Cache**: 2-8GB (depending on models used)
- **Processed Data**: Variable (see storage estimates below)

## Storage Requirements

### Per Video Processing

| Video Length | Frames (5s interval) | Frame Storage | ChromaDB Data | Total per Video |
|--------------|---------------------|---------------|---------------|-----------------
| 45 min TV Episode | ~540 frames | ~150MB | ~50MB | ~200MB |
| 90 min Movie | ~1,080 frames | ~300MB | ~100MB | ~400MB |
| 3 hour Movie | ~2,160 frames | ~600MB | ~200MB | ~800MB |

### Collection Size Estimates

| Collection Size | Total Storage | ChromaDB Size | Search Performance |
|----------------|---------------|---------------|-------------------|
| 10 episodes | ~2GB | ~500MB | Excellent |
| 50 episodes | ~10GB | ~2.5GB | Excellent |
| 100 episodes | ~20GB | ~5GB | Very Good |
| 500 episodes | ~100GB | ~25GB | Good |
| 1000+ episodes | ~200GB+ | ~50GB+ | Requires optimization |

## Processing Time Estimates

### Hardware Performance

| Hardware Configuration | 45min Episode | Throughput |
|-----------------------|---------------|------------|
| CPU-only (8-core) | 15-30 minutes | 1.5-3x realtime |
| CPU + GPU (RTX 3060) | 8-15 minutes | 3-6x realtime |
| CPU + GPU (RTX 4080) | 5-10 minutes | 4.5-9x realtime |
| High-end (Threadripper + A6000) | 3-6 minutes | 7.5-15x realtime |

### Processing Breakdown

For a typical 45-minute episode:

1. **Frame Extraction**: 30-50% of total time
2. **Scene Detection**: 10-20% of total time
3. **AI Embedding Generation**: 40-60% of total time
4. **Database Operations**: <5% of total time

## Cost Estimates

### Hardware Costs (2024 Pricing)

#### Budget Setup (~$800-1200)
- Mid-range CPU + 16GB RAM + GTX 1660 Ti/RTX 3060
- Suitable for personal collections (10-50 episodes)

#### Recommended Setup (~$1500-2500)
- High-end CPU + 32GB RAM + RTX 4070/4080
- Suitable for medium collections (50-200 episodes)

#### Enterprise Setup (~$3000-8000+)
- Workstation CPU + 64GB+ RAM + RTX 4090/A6000
- Suitable for large collections (500+ episodes)

### Cloud Processing Costs

If using cloud computing (AWS/GCP/Azure):

| Instance Type | Cost per Hour | Episodes per Hour | Cost per Episode |
|---------------|---------------|-------------------|------------------|
| CPU-only (c5.2xlarge) | $0.34 | 2-4 | $0.09-$0.17 |
| GPU (p3.2xlarge) | $3.06 | 6-10 | $0.31-$0.51 |
| High-GPU (p4d.2xlarge) | $4.50 | 8-12 | $0.38-$0.56 |

### Electricity Costs

Estimated power consumption during processing:

- **CPU-only system**: 150-250W (~$0.02-0.04 per hour)
- **CPU + GPU system**: 300-500W (~$0.04-0.07 per hour)
- **High-end system**: 500-800W (~$0.07-0.11 per hour)

*Based on $0.15/kWh electricity rate*

## Performance Optimization

### Cost-Effective Optimizations

1. **Use SSD storage** - 20-30% faster processing
2. **Adequate RAM** - Prevents disk swapping during processing
3. **GPU acceleration** - 2-4x speed improvement for AI operations
4. **Batch processing** - Process multiple files in sequence for efficiency

### Advanced Optimizations

1. **Mixed precision** - Reduce GPU memory usage without quality loss
2. **Model caching** - Keep frequently used models in memory
3. **Parallel processing** - Process multiple videos simultaneously
4. **Storage optimization** - Use compression for archived frames

## Scaling Considerations

### Small Scale (Personal Use)

- **Collection**: 10-100 episodes
- **Hardware**: Consumer-grade PC with optional GPU
- **Processing**: Overnight batch processing
- **Storage**: Local SSD

### Medium Scale (Small Business)

- **Collection**: 100-1000 episodes
- **Hardware**: Workstation-class with dedicated GPU
- **Processing**: Dedicated processing periods
- **Storage**: Network-attached storage (NAS)

### Large Scale (Enterprise)

- **Collection**: 1000+ episodes
- **Hardware**: Multiple processing nodes or cloud infrastructure
- **Processing**: Continuous processing pipeline
- **Storage**: Distributed storage systems
- **Additional considerations**: Load balancing, redundancy, monitoring

## ROI Considerations

### Time Savings

- **Manual cataloging**: 2-4 hours per episode
- **Automated processing**: 15-30 minutes per episode
- **Search efficiency**: Seconds vs. hours for content discovery

### Use Case Value

1. **Content Production**: Faster B-roll and reference finding
2. **Media Libraries**: Automated cataloging and search
3. **Research**: Quick content analysis and citation
4. **Education**: Efficient lesson material sourcing

## Recommendations

### Getting Started

1. **Start Small**: Process 10-20 episodes to understand requirements
2. **Monitor Performance**: Track processing times and resource usage
3. **Optimize Gradually**: Upgrade hardware based on actual usage patterns
4. **Plan Storage**: Account for 10-20x original video size for processed data

### Production Deployment

1. **Invest in SSDs**: Critical for performance at scale
2. **GPU Acceleration**: Essential for processing large collections
3. **Backup Strategy**: Regular backups of processed embeddings
4. **Monitoring**: Track processing success rates and performance metrics

This document should be updated periodically as hardware costs, processing efficiency, and system requirements evolve.
