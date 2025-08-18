#!/usr/bin/env python3
"""Simplified CLI interface for Media Vectorizer - ChromaDB only."""

import logging
import re
from pathlib import Path
from typing import Optional, Dict, Any
import json

import click
from tqdm import tqdm

from config.settings import settings
from src.processors.media_scanner import MediaScanner
from src.processors.video_processor import VideoProcessor
from src.processors.subtitle_processor import SubtitleProcessor
from src.models.model_manager import ModelManager
from src.database.vector_db import VectorDatabase
from src.database.vector_config import create_default_config, CollectionType
from src.utils.logging import get_logger

logger = get_logger(__name__)


def sanitize_path_component(name: str) -> str:
    """Sanitize a string to be safe for use in file paths on Windows.
    
    Args:
        name: String to sanitize
        
    Returns:
        Sanitized string safe for Windows paths
    """
    # Remove or replace invalid Windows path characters
    # Invalid characters: < > : " | ? * \ /
    sanitized = re.sub(r'[<>:"|?*\\/]', '_', name)
    
    # Remove leading/trailing spaces and dots (Windows restriction)
    sanitized = sanitized.strip(' .')
    
    # Replace multiple consecutive underscores with single underscore
    sanitized = re.sub(r'_+', '_', sanitized)
    
    # Ensure it's not empty
    if not sanitized:
        sanitized = "Unknown"
    
    return sanitized


def get_database_base_directory(ctx: click.Context) -> Path:
    """Get the effective database base directory from context or configuration.
    
    Args:
        ctx: Click context object
        
    Returns:
        Path to the base directory for databases
    """
    # Priority order: CLI global option -> CLI context -> environment -> config default
    if ctx.obj and ctx.obj.get('db_base_dir'):
        return ctx.obj['db_base_dir']
    elif settings.vector_db.base_directory:
        return settings.vector_db.base_directory
    else:
        return settings.vector_db.persist_directory


def create_processing_marker(file_path: Path, status: str):
    """Create filesystem marker for processing status."""
    # Use centralized processing markers directory
    markers_dir = Path("/app/.processing_markers")
    markers_dir.mkdir(exist_ok=True)
    
    # Create unique marker filename using full path hash to avoid conflicts
    import hashlib
    file_hash = hashlib.md5(str(file_path).encode()).hexdigest()[:8]
    marker_file = markers_dir / f"{file_path.stem}_{file_hash}.{status}"
    marker_file.touch()
    
    # Remove old status markers
    old_statuses = ['processing', 'completed', 'failed']
    old_statuses.remove(status)
    for old_status in old_statuses:
        old_marker = markers_dir / f"{file_path.stem}_{file_hash}.{old_status}"
        if old_marker.exists():
            old_marker.unlink()


def get_processing_status(file_path: Path) -> str:
    """Get processing status from filesystem markers."""
    # Use centralized processing markers directory
    markers_dir = Path("/app/.processing_markers")
    if not markers_dir.exists():
        return "pending"
    
    # Create unique marker filename using full path hash
    import hashlib
    file_hash = hashlib.md5(str(file_path).encode()).hexdigest()[:8]
    stem = file_path.stem
    
    if (markers_dir / f"{stem}_{file_hash}.completed").exists():
        return "completed"
    elif (markers_dir / f"{stem}_{file_hash}.processing").exists():
        return "processing"
    elif (markers_dir / f"{stem}_{file_hash}.failed").exists():
        return "failed"
    else:
        return "pending"


@click.group()
@click.option('--debug', is_flag=True, help='Enable debug logging')
@click.option('--config', type=click.Path(), help='Path to config file')
@click.option('--db-base-dir', type=click.Path(), help='Base directory for ChromaDB databases (overrides config)')
@click.pass_context
def cli(ctx: click.Context, debug: bool, config: Optional[str], db_base_dir: Optional[str]):
    """Media Vectorizer - Creates separate databases per series for true isolation."""
    if debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
    
    # Store the custom db_base_dir in context for subcommands
    ctx.ensure_object(dict)
    ctx.obj['db_base_dir'] = Path(db_base_dir) if db_base_dir else None
    
    logger.info("Media Vectorizer CLI initialized (ChromaDB-only mode)")


@cli.command()
@click.argument('media_path', type=click.Path(exists=True, path_type=Path))
@click.option('--series-name', required=True, help='Name of the series/collection')
@click.option('--frame-interval', default=5, help='Frame extraction interval in seconds')
@click.option('--workers', default=1, help='Number of parallel workers')
@click.option('--resume', is_flag=True, help='Resume processing from where it left off')
@click.option('--db-dir', type=click.Path(), help='Specific database directory (creates new or uses existing)')
@click.option('--device', type=click.Choice(['auto', 'cuda', 'cpu', 'mps']), default='auto',
              help='Device to use for AI models (auto=best available, cuda=GPU, cpu=CPU, mps=Apple Silicon)')
@click.option('--disable-gpu', is_flag=True, help='Force CPU-only processing (overrides --device)')
@click.option('--mixed-precision/--no-mixed-precision', default=True,
              help='Enable/disable mixed precision (FP16) for faster GPU inference')
@click.option('--batch-size', type=int, help='Override default batch size for model inference')
@click.pass_context
def process(ctx: click.Context, media_path: Path, series_name: str, frame_interval: int, workers: int, resume: bool, db_dir: Optional[str], device: str, disable_gpu: bool, mixed_precision: bool, batch_size: Optional[int]):
    """Process media files to generate embeddings in series-specific database.
    
    Each series gets its own isolated ChromaDB database to prevent mixing
    of different franchises or content types.
    
    GPU Options:
    - Use --device to specify processing device (auto/cuda/cpu/mps)
    - Use --disable-gpu to force CPU-only processing
    - Use --mixed-precision/--no-mixed-precision to control FP16 optimization
    - Use --batch-size to optimize memory usage vs speed
    """
    click.echo(f"Processing media files in: {media_path}")
    click.echo(f"Series name: {series_name}")
    
    if not series_name.strip():
        click.echo("Error: Series name cannot be empty", err=True)
        return
    
    try:
        # Configure device settings
        if disable_gpu:
            actual_device = 'cpu'
            click.echo("GPU disabled - using CPU-only processing")
        else:
            from src.models.config import DeviceType, DeviceManager
            
            if device == 'auto':
                actual_device = DeviceManager.get_available_device(DeviceType.AUTO)
                click.echo(f"Auto-detected device: {actual_device}")
            else:
                actual_device = DeviceManager.get_available_device(DeviceType(device))
                click.echo(f"Using specified device: {actual_device}")
        
        # Display device information
        if actual_device == 'cuda':
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                click.echo(f"GPU: {gpu_name} ({gpu_memory:.1f}GB)")
                click.echo(f"Mixed precision: {'enabled' if mixed_precision else 'disabled'}")
            else:
                click.echo("Warning: CUDA requested but not available, falling back to CPU")
                actual_device = 'cpu'
        elif actual_device == 'mps':
            click.echo("Using Apple Metal Performance Shaders (MPS)")
        else:
            click.echo("Using CPU processing")
        
        # Configure model settings
        from src.models.config import CLIPConfig, TextEncoderConfig, DeviceType
        
        clip_config = CLIPConfig(
            device=DeviceType(actual_device)
        )
        text_config = TextEncoderConfig(
            device=DeviceType(actual_device)
        )
        
        # Override batch size if specified
        if batch_size:
            clip_config.batch_size = batch_size
            text_config.batch_size = batch_size
            click.echo(f"Using custom batch size: {batch_size}")
        
        # Configure mixed precision
        if hasattr(clip_config, 'performance') and clip_config.performance:
            clip_config.performance.enable_mixed_precision = mixed_precision
        if hasattr(text_config, 'performance') and text_config.performance:
            text_config.performance.enable_mixed_precision = mixed_precision
        
        # Initialize components
        scanner = MediaScanner()
        video_processor = VideoProcessor()
        subtitle_processor = SubtitleProcessor()
        
        # Initialize model manager with custom configs
        from src.models.config import ModelConfig
        model_config = ModelConfig(
            clip=clip_config,
            text_encoder=text_config
        )
        model_manager = ModelManager()
        
        # Determine database directory
        if db_dir:
            # User specified a specific database directory
            series_db_path = Path(db_dir)
            if series_db_path.exists():
                click.echo(f"Using existing database directory: {series_db_path}")
            else:
                click.echo(f"Creating new database directory: {series_db_path}")
        else:
            # Use configured base directory (could be custom or default)
            base_dir = get_database_base_directory(ctx)
            series_db_path = base_dir / sanitize_path_component(series_name)
            if ctx.obj and ctx.obj.get('db_base_dir'):
                click.echo(f"Using custom base directory: {base_dir}")
            elif settings.vector_db.base_directory:
                click.echo(f"Using configured base directory: {base_dir}")
            else:
                click.echo(f"Using default base directory: {base_dir}")
        
        # Initialize series-specific vector database
        vector_config = create_default_config(str(series_db_path), series_name)
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        click.echo(f"Database path: {series_db_path}")
        
        # Scan for media files
        click.echo("Scanning for media files...")
        scan_result = scanner.scan_directory(str(media_path))
        media_files = scan_result.media_files
        click.echo(f"Found {len(media_files)} media files")
        
        if not media_files:
            click.echo("No media files found!")
            return
        
        # Filter files if resuming
        if resume:
            unprocessed_files = []
            for media_file in media_files:
                file_path = Path(media_file.file_path)
                status = get_processing_status(file_path)
                if status not in ['completed']:
                    unprocessed_files.append(media_file)
            
            media_files = unprocessed_files
            click.echo(f"Resuming: {len(media_files)} files remaining to process")
        
        # Process each media file
        with tqdm(total=len(media_files), desc="Processing files") as pbar:
            for media_file in media_files:
                try:
                    _process_single_file(
                        media_file, series_name, frame_interval,
                        video_processor, subtitle_processor, 
                        model_manager, vector_db
                    )
                    pbar.update(1)
                except Exception as e:
                    logger.error(f"Failed to process {media_file.file_path}: {e}")
                    create_processing_marker(Path(media_file.file_path), 'failed')
                    pbar.update(1)
        
        click.echo("Processing completed!")
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.argument('query', type=str)
@click.option('--limit', default=10, help='Maximum number of results')
@click.option('--series', help='Filter by series name')
@click.option('--type', 'search_type',
              type=click.Choice(['text', 'image']),
              default='text',
              help='Search type')
@click.option('--scene-context', is_flag=True, help='Group results by scene')
@click.option('--db-dir', type=click.Path(), help='Specific database directory to search in')
@click.pass_context
def search(ctx: click.Context, query: str, limit: int, series: Optional[str], search_type: str, scene_context: bool, db_dir: Optional[str]):
    """Search through processed media in series-specific databases.
    
    With series isolation, you must specify --series to search within a specific
    franchise database. This prevents mixing results from different series.
    """
    click.echo(f"Searching for: '{query}' (type: {search_type})")
    if scene_context:
        click.echo("Grouping results by scene context")
    
    try:
        # Determine database directory and path
        if db_dir:
            # User specified a specific database directory
            series_db_path = Path(db_dir)
            if not series_db_path.exists():
                click.echo(f"Database directory not found: {series_db_path}")
                return
            
            # Extract series name from directory or use provided series name
            actual_series_name = series or series_db_path.name
            click.echo(f"Searching in specified database: {series_db_path}")
            
        elif not series:
            click.echo("\nError: Either --series or --db-dir is required for searching")
            click.echo("Available series:")
            
            # Determine base directory for listing available series
            base_db_path = get_database_base_directory(ctx)
            
            if base_db_path.exists():
                series_dirs = []
                for item in base_db_path.iterdir():
                    if item.is_dir() and (item / "chroma.sqlite3").exists():
                        series_dirs.append(item.name)
                
                if series_dirs:
                    for series_name in sorted(series_dirs):
                        click.echo(f"  - {series_name}")
                    click.echo(f"\nExample: python main.py search \"{query}\" --series \"{series_dirs[0]}\"")
                    click.echo(f"     or: python main.py search \"{query}\" --db-dir \"/path/to/database\"")
                else:
                    click.echo("  No series databases found. Process some media first.")
            
            return
        
        else:
            # Use series name to determine path
            base_dir = get_database_base_directory(ctx)
            series_db_path = base_dir / sanitize_path_component(series)
            actual_series_name = series
            
            if not series_db_path.exists():
                click.echo(f"No database found for series: {series}")
                click.echo("Run the process command first to create embeddings for this series.")
                return
            
            click.echo(f"Searching in series database: {series_db_path}")
        
        # Initialize vector database
        vector_config = create_default_config(str(series_db_path), actual_series_name)
        vector_db = VectorDatabase(vector_config)
        vector_db.initialize()
        
        model_manager = ModelManager()
        
        # No need for series filters since each database contains only one series
        filters = {}
        
        if search_type == 'text':
            # Generate text embedding
            text_encoder = model_manager.get_text_encoder()
            query_embedding = text_encoder.encode_text(query)
            
            # Search vector database with optional scene context
            if scene_context:
                results = vector_db.search_text_with_scene_context(
                    query_embedding, k=limit, filters=filters
                )
            else:
                results = vector_db.search_text(
                    query_embedding, k=limit, filters=filters
                )
            
        else:  # image search
            # For image search, query should be path to image
            query_path = Path(query)
            if not query_path.exists():
                click.echo(f"Image file not found: {query}")
                return
                
            clip_encoder = model_manager.get_clip_encoder()
            query_embedding = clip_encoder.encode_image(str(query_path))
            
            # Search vector database with optional scene context
            if scene_context:
                results = vector_db.search_images_with_scene_context(
                    query_embedding, k=limit, filters=filters
                )
            else:
                results = vector_db.search_images(
                    query_embedding, k=limit, filters=filters
                )
        
        # Display results
        if not results:
            click.echo("No results found.")
            return
            
        if scene_context and results:
            # Display scene-grouped results
            click.echo(f"\nFound {len(results)} scenes:")
            click.echo("-" * 60)
            
            for i, scene_group in enumerate(results):
                click.echo(f"Scene {i+1}:")
                click.echo(f"  Score: {scene_group['best_similarity']:.3f}")
                click.echo(f"  Series: {scene_group.get('series_name', 'Unknown')}")
                click.echo(f"  Episode: {scene_group.get('episode_title', 'Unknown')}")
                
                # Format scene time range
                start_ms = scene_group.get('scene_start_ms', 0)
                end_ms = scene_group.get('scene_end_ms', 0)
                start_time = f"{start_ms // 60000}:{(start_ms % 60000) // 1000:02d}"
                end_time = f"{end_ms // 60000}:{(end_ms % 60000) // 1000:02d}"
                
                scene_ref = f"Scene ({start_time}-{end_time})"
                if scene_group.get('scene_type'):
                    scene_ref = f"{scene_group['scene_type'].title()} {scene_ref}"
                
                click.echo(f"  Scene: {scene_ref}")
                click.echo(f"  Duration: {(end_ms - start_ms) / 1000:.1f}s")
                click.echo(f"  Matches: {len(scene_group['results'])}")
                
                # Show top match from this scene
                if scene_group['results']:
                    top_match = scene_group['results'][0]
                    if search_type == 'text':
                        content = top_match['metadata'].get('text_content', '')
                        click.echo(f"  Top match: {content[:80]}...")
                    else:
                        frame_path = top_match['metadata'].get('frame_path', '')
                        click.echo(f"  Top match: {Path(frame_path).name}")
                
                click.echo()
        else:
            # Display regular results
            click.echo(f"\nFound {len(results)} results:")
            click.echo("-" * 60)
            
            for i, result in enumerate(results):
                metadata = result['metadata']
                similarity = result['similarity']
                
                click.echo(f"Result {i+1}:")
                click.echo(f"  Score: {similarity:.3f}")
                click.echo(f"  Series: {metadata.get('series_name', 'Unknown')}")
                click.echo(f"  Episode: {metadata.get('episode_title', 'Unknown')}")
                
                # Show scene context if available
                if metadata.get('scene_id'):
                    start_ms = metadata.get('scene_start_ms', 0)
                    end_ms = metadata.get('scene_end_ms', 0)
                    start_time = f"{start_ms // 60000}:{(start_ms % 60000) // 1000:02d}"
                    end_time = f"{end_ms // 60000}:{(end_ms % 60000) // 1000:02d}"
                    
                    scene_ref = f"Scene ({start_time}-{end_time})"
                    if metadata.get('scene_type'):
                        scene_ref = f"{metadata['scene_type'].title()} {scene_ref}"
                    
                    click.echo(f"  Scene: {scene_ref}")
                else:
                    # Fallback to timestamp
                    click.echo(f"  Timestamp: {metadata.get('timestamp_ms', 0) / 1000:.1f}s")
                
                if search_type == 'text':
                    content = metadata.get('text_content', '')
                    click.echo(f"  Content: {content[:100]}...")
                else:
                    file_path = metadata.get('file_path', '')
                    click.echo(f"  Frame: {file_path}")
                
                click.echo()
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.option('--series', help='Show status for specific series only')
@click.option('--db-dir', type=click.Path(), help='Show status for specific database directory')
@click.option('--device-info', is_flag=True, help='Show detailed device and model information')
@click.pass_context
def status(ctx: click.Context, series: Optional[str], db_dir: Optional[str], device_info: bool):
    """Show processing status and statistics."""
    try:
        # Show device information if requested
        if device_info:
            click.echo("Device and Model Information")
            click.echo("=" * 40)
            
            try:
                from src.models.config import DeviceManager
                from src.models.model_manager import ModelManager
                import torch
                
                # Device availability
                click.echo("Available Devices:")
                click.echo(f"  CPU: Always available")
                click.echo(f"  CUDA: {'Available' if torch.cuda.is_available() else 'Not available'}")
                
                if torch.cuda.is_available():
                    gpu_count = torch.cuda.device_count()
                    for i in range(gpu_count):
                        gpu_name = torch.cuda.get_device_name(i)
                        gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
                        gpu_allocated = torch.cuda.memory_allocated(i) / (1024**3)
                        click.echo(f"    GPU {i}: {gpu_name} ({gpu_memory:.1f}GB total, {gpu_allocated:.2f}GB used)")
                
                mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
                click.echo(f"  MPS (Apple): {'Available' if mps_available else 'Not available'}")
                
                # Recommended device
                recommended = DeviceManager.get_available_device()
                click.echo(f"\nRecommended device: {recommended}")
                
                # Model manager info
                model_manager = ModelManager()
                device_info_dict = model_manager.get_device_info()
                perf_stats = model_manager.get_performance_stats()
                
                click.echo(f"\nModel Manager Statistics:")
                click.echo(f"  Cached models: {perf_stats.get('cached_models_count', 0)}")
                click.echo(f"  Cache hit rate: {perf_stats.get('cache_hit_rate', 0):.1%}")
                click.echo(f"  Total models loaded: {perf_stats.get('models_loaded', 0)}")
                click.echo(f"  Average load time: {perf_stats.get('avg_load_time', 0):.2f}s")
                
                if 'system_memory_percent' in perf_stats:
                    click.echo(f"  System memory usage: {perf_stats['system_memory_percent']:.1f}%")
                
                if 'gpu_memory_percent' in perf_stats:
                    click.echo(f"  GPU memory usage: {perf_stats['gpu_memory_percent']:.1f}%")
                
                click.echo()
                
            except Exception as e:
                click.echo(f"Error getting device information: {e}")
                click.echo()
        
        if db_dir:
            # Show status for specific database directory
            series_db_path = Path(db_dir)
            if not series_db_path.exists():
                click.echo(f"Database directory not found: {series_db_path}")
                return
                
            # Use directory name as series name if not provided
            series_name = series or series_db_path.name
            vector_config = create_default_config(str(series_db_path), series_name)
            vector_db = VectorDatabase(vector_config)
            vector_db.initialize()
            
            # Get vector database stats
            image_stats = vector_db.get_collection_stats(CollectionType.IMAGE)
            text_stats = vector_db.get_collection_stats(CollectionType.TEXT)
            
            click.echo(f"Status for Database: {series_db_path}")
            click.echo("=" * 40)
            click.echo(f"Database path: {series_db_path}")
            click.echo(f"Series name: {series_name}")
            click.echo(f"Image embeddings: {image_stats['count']}")
            click.echo(f"Text embeddings: {text_stats['count']}")
            
        elif series:
            # Show status for specific series
            base_dir = get_database_base_directory(ctx)
            series_db_path = base_dir / sanitize_path_component(series)
            if not series_db_path.exists():
                click.echo(f"No database found for series: {series}")
                return
                
            vector_config = create_default_config(str(series_db_path), series)
            vector_db = VectorDatabase(vector_config)
            vector_db.initialize()
            
            # Get vector database stats
            image_stats = vector_db.get_collection_stats(CollectionType.IMAGE)
            text_stats = vector_db.get_collection_stats(CollectionType.TEXT)
            
            click.echo(f"Status for Series: {series}")
            click.echo("=" * 40)
            click.echo(f"Database path: {series_db_path}")
            click.echo(f"Image embeddings: {image_stats['count']}")
            click.echo(f"Text embeddings: {text_stats['count']}")
        else:
            # Show overview of all series databases
            base_db_path = get_database_base_directory(ctx)
            if ctx.obj.get('db_base_dir'):
                click.echo(f"Media Vectorizer Status - Custom Base Directory: {base_db_path}")
            else:
                click.echo("Media Vectorizer Status - All Series")
                
            if not base_db_path.exists():
                click.echo("No databases found")
                return
                
            click.echo("=" * 40)
            
            # Find all series directories
            series_dirs = []
            for item in base_db_path.iterdir():
                if item.is_dir() and (item / "chroma.sqlite3").exists():
                    series_dirs.append(item)
            
            if not series_dirs:
                click.echo("No series databases found")
                return
            
            total_image_embeddings = 0
            total_text_embeddings = 0
            
            for series_dir in sorted(series_dirs):
                try:
                    vector_config = create_default_config(str(series_dir), series_dir.name)
                    vector_db = VectorDatabase(vector_config)
                    vector_db.initialize()
                    
                    image_stats = vector_db.get_collection_stats(CollectionType.IMAGE)
                    text_stats = vector_db.get_collection_stats(CollectionType.TEXT)
                    
                    series_name = series_dir.name
                    click.echo(f"\nSeries: {series_name}")
                    click.echo(f"  Path: {series_dir}")
                    click.echo(f"  Image embeddings: {image_stats['count']}")
                    click.echo(f"  Text embeddings: {text_stats['count']}")
                    
                    total_image_embeddings += image_stats['count']
                    total_text_embeddings += text_stats['count']
                    
                    vector_db.close()
                except Exception as e:
                    click.echo(f"  Error reading database: {e}")
            
            click.echo(f"\nTotal across all series:")
            click.echo(f"  Total image embeddings: {total_image_embeddings}")
            click.echo(f"  Total text embeddings: {total_text_embeddings}")
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.pass_context
def list_series(ctx: click.Context):
    """List all available series databases."""
    try:
        base_db_path = get_database_base_directory(ctx)
        if ctx.obj.get('db_base_dir'):
            click.echo(f"Available Series in: {base_db_path}")
        else:
            click.echo("Available Series:")
            
        if not base_db_path.exists():
            click.echo("No databases found")
            return
            
        # Find all series directories
        series_dirs = []
        for item in base_db_path.iterdir():
            if item.is_dir() and (item / "chroma.sqlite3").exists():
                series_dirs.append(item.name)
        
        if not series_dirs:
            click.echo("No series databases found")
            return
        
        click.echo("-" * 20)
        for series_name in sorted(series_dirs):
            click.echo(f"  {series_name}")
        
        click.echo(f"\nTotal: {len(series_dirs)} series")
        click.echo("\nTip: Use 'python main.py status --series <name>' for detailed info")
        click.echo("     Use 'python main.py search \"query\" --series <name>' to search")
        click.echo("     Use --db-base-dir to specify custom base directory")
        click.echo("     Use --db-dir to work with specific database directories")
        
    except Exception as e:
        logger.error(f"List series failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
@click.option('--base-dir', type=click.Path(), help='Base directory to scan for databases')
@click.pass_context
def list_databases(ctx: click.Context, base_dir: Optional[str]):
    """List all ChromaDB databases in the specified or default directory."""
    try:
        if base_dir:
            scan_path = Path(base_dir)
        else:
            scan_path = get_database_base_directory(ctx)
            
        click.echo(f"Scanning for ChromaDB databases in: {scan_path}")
        
        if not scan_path.exists():
            click.echo("Directory does not exist")
            return
            
        # Find all ChromaDB database directories
        db_dirs = []
        for item in scan_path.rglob("chroma.sqlite3"):
            db_dir = item.parent
            # Get relative path for cleaner display
            try:
                rel_path = db_dir.relative_to(scan_path)
            except ValueError:
                rel_path = db_dir
            db_dirs.append((str(rel_path), db_dir))
        
        if not db_dirs:
            click.echo("No ChromaDB databases found")
            return
        
        click.echo("\nFound ChromaDB databases:")
        click.echo("-" * 40)
        
        for rel_path, full_path in sorted(db_dirs):
            click.echo(f"  {rel_path}")
            click.echo(f"    Full path: {full_path}")
            
            # Try to get basic stats
            try:
                # Determine series name from directory
                series_name = full_path.name
                vector_config = create_default_config(str(full_path), series_name)
                vector_db = VectorDatabase(vector_config)
                vector_db.initialize()
                
                image_stats = vector_db.get_collection_stats(CollectionType.IMAGE)
                text_stats = vector_db.get_collection_stats(CollectionType.TEXT)
                
                click.echo(f"    Image embeddings: {image_stats['count']}")
                click.echo(f"    Text embeddings: {text_stats['count']}")
                
                vector_db.close()
            except Exception as e:
                click.echo(f"    Error reading database: {e}")
            
            click.echo()
        
        click.echo(f"Total: {len(db_dirs)} databases")
        click.echo("\nTip: Use --db-dir to work with a specific database:")
        if db_dirs:
            example_path = db_dirs[0][1]
            click.echo(f"     python main.py search \"query\" --db-dir \"{example_path}\"")
            click.echo(f"     python main.py status --db-dir \"{example_path}\"")
        
    except Exception as e:
        logger.error(f"List databases failed: {e}")
        click.echo(f"Error: {e}", err=True)


@cli.command()
def database_help():
    """Show help for database directory configuration options."""
    click.echo("ChromaDB Database Directory Configuration Help")
    click.echo("=" * 50)
    click.echo()
    click.echo("The Media Vectorizer supports multiple ways to configure where ChromaDB databases are stored:")
    click.echo()
    click.echo("1. GLOBAL OPTIONS (apply to all commands):")
    click.echo("   --db-base-dir PATH    Override the base directory for all databases")
    click.echo()
    click.echo("2. COMMAND-SPECIFIC OPTIONS:")
    click.echo("   --db-dir PATH         Use a specific database directory (for process/search/status)")
    click.echo()
    click.echo("3. ENVIRONMENT VARIABLES:")
    click.echo("   CHROMA_BASE_DIRECTORY      Sets the base directory for all databases")
    click.echo("   CHROMA_PERSIST_DIRECTORY   Sets the default database directory (if base not set)")
    click.echo()
    click.echo("4. CONFIGURATION FILE:")
    click.echo("   Edit config/settings.py to set default paths")
    click.echo()
    click.echo("EXAMPLES:")
    click.echo()
    click.echo("# Use custom base directory for all operations:")
    click.echo("python main.py --db-base-dir /my/databases process /media --series 'Star Trek'")
    click.echo("python main.py --db-base-dir /my/databases search 'query' --series 'Star Trek'")
    click.echo()
    click.echo("# Use specific database directory:")
    click.echo("python main.py process /media --series 'Star Trek' --db-dir /specific/db/path")
    click.echo("python main.py search 'query' --db-dir /specific/db/path")
    click.echo()
    click.echo("# Set environment variable:")
    click.echo("export CHROMA_BASE_DIRECTORY=/my/databases")
    click.echo("python main.py process /media --series 'Star Trek'")
    click.echo()
    click.echo("# List all databases:")
    click.echo("python main.py list-databases --base-dir /path/to/scan")
    click.echo()
    click.echo("DIRECTORY STRUCTURE:")
    click.echo("When using series names, the structure is:")
    click.echo("  base-directory/")
    click.echo("  ├── Series_Name_1/")
    click.echo("  │   ├── chroma.sqlite3")
    click.echo("  │   └── [collection files]")
    click.echo("  └── Series_Name_2/")
    click.echo("      ├── chroma.sqlite3")
    click.echo("      └── [collection files]")
    click.echo()
    click.echo("When using --db-dir, you point directly to a database directory.")


@cli.command()
def device_info():
    """Show detailed device capabilities and AI model information."""
    try:
        from src.models.config import DeviceManager, CLIPModelVariant, TextModelVariant, ModelDimensions
        from src.models.model_manager import ModelManager
        import torch
        
        click.echo("Media Vectorizer - Device and Model Information")
        click.echo("=" * 50)
        
        # System information
        click.echo("\nSYSTEM DEVICES:")
        click.echo(f"  CPU: Always available")
        
        # CUDA information
        cuda_available = torch.cuda.is_available()
        click.echo(f"  CUDA: {'✓ Available' if cuda_available else '✗ Not available'}")
        
        if cuda_available:
            gpu_count = torch.cuda.device_count()
            click.echo(f"    GPU Count: {gpu_count}")
            
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                props = torch.cuda.get_device_properties(i)
                gpu_memory_gb = props.total_memory / (1024**3)
                gpu_allocated_gb = torch.cuda.memory_allocated(i) / (1024**3)
                gpu_reserved_gb = torch.cuda.memory_reserved(i) / (1024**3)
                
                click.echo(f"    GPU {i}: {gpu_name}")
                click.echo(f"      Total Memory: {gpu_memory_gb:.1f}GB")
                click.echo(f"      Allocated: {gpu_allocated_gb:.2f}GB")
                click.echo(f"      Reserved: {gpu_reserved_gb:.2f}GB")
                click.echo(f"      Compute Capability: {props.major}.{props.minor}")
        
        # MPS information
        mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        click.echo(f"  MPS (Apple Silicon): {'✓ Available' if mps_available else '✗ Not available'}")
        
        # Recommended device
        recommended = DeviceManager.get_available_device()
        click.echo(f"\nRECOMMENDED DEVICE: {recommended.upper()}")
        
        # Available models
        click.echo("\nAVAILABLE AI MODELS:")
        
        click.echo("  CLIP Models (Image/Text):")
        for variant in CLIPModelVariant:
            dimension = ModelDimensions.CLIP_DIMENSIONS.get(variant, "Unknown")
            click.echo(f"    - {variant.value} (dim: {dimension})")
        
        click.echo("\n  Text Models (Dialogue/Subtitles):")
        for variant in TextModelVariant:
            dimension = ModelDimensions.TEXT_DIMENSIONS.get(variant, "Unknown")
            click.echo(f"    - {variant.value} (dim: {dimension})")
        
        # Model manager statistics if available
        try:
            model_manager = ModelManager()
            perf_stats = model_manager.get_performance_stats()
            
            click.echo("\nMODEL MANAGER STATUS:")
            click.echo(f"  Cached models: {perf_stats.get('cached_models_count', 0)}")
            click.echo(f"  Total loaded: {perf_stats.get('models_loaded', 0)}")
            click.echo(f"  Cache hit rate: {perf_stats.get('cache_hit_rate', 0):.1%}")
            click.echo(f"  Average load time: {perf_stats.get('avg_load_time', 0):.2f}s")
            
            if perf_stats.get('system_memory_percent'):
                click.echo(f"  System memory: {perf_stats['system_memory_percent']:.1f}%")
            if perf_stats.get('gpu_memory_percent'):
                click.echo(f"  GPU memory: {perf_stats['gpu_memory_percent']:.1f}%")
        
        except Exception as e:
            click.echo(f"\nModel manager not initialized yet.")
        
        # Usage examples
        click.echo("\nUSAGE EXAMPLES:")
        click.echo("  # Use GPU (if available)")
        click.echo("  python main.py process /media --series 'My Series' --device cuda")
        click.echo("  ")
        click.echo("  # Force CPU processing")
        click.echo("  python main.py process /media --series 'My Series' --disable-gpu")
        click.echo("  ")
        click.echo("  # Custom batch size for memory optimization")
        click.echo("  python main.py process /media --series 'My Series' --batch-size 16")
        click.echo("  ")
        click.echo("  # Disable mixed precision (if having issues)")
        click.echo("  python main.py process /media --series 'My Series' --no-mixed-precision")
        
    except Exception as e:
        logger.error(f"Device info failed: {e}")
        click.echo(f"Error: {e}", err=True)


def _process_single_file(
    media_file,
    series_name: str,
    frame_interval: int,
    video_processor: VideoProcessor,
    subtitle_processor: SubtitleProcessor,
    model_manager: ModelManager,
    vector_db: VectorDatabase
):
    """Process a single media file and store embedings with rich metadata."""
    import time
    
    file_path = Path(media_file.file_path)
    processing_start = time.time()
    
    logger.info(f"Starting processing of {file_path.name}")
    
    # Mark as processing
    create_processing_marker(file_path, 'processing')
    
    try:
        # Create base metadata from media file
        base_metadata = {
            'series_name': series_name,
            'episode_title': media_file.title or file_path.stem,
            'file_path': str(file_path),
            'file_size_bytes': media_file.file_size_bytes,
            'season': media_file.season,
            'episode': media_file.episode,
            'year': media_file.year,
            'file_hash': media_file.file_hash,
        }
        
        # Add video metadata if available
        if media_file.video_metadata:
            video_metadata_update = {
                'duration_ms': media_file.video_metadata.duration_ms,
                'width': media_file.video_metadata.width,
                'height': media_file.video_metadata.height,
                'fps': media_file.video_metadata.fps,
                'codec': media_file.video_metadata.codec,
            }
            base_metadata.update(video_metadata_update)
        
        # Extract frames and detect scenes
        frame_start = time.time()
        logger.info(f"Starting frame extraction...")
        
        # Sanitize series name for Windows path compatibility
        sanitized_series_name = sanitize_path_component(series_name)
        frames_dir = settings.processing.frames_path / f"series_{sanitized_series_name}" / file_path.stem
        frames_dir.mkdir(parents=True, exist_ok=True)
        
        # Use scene detection if available
        if hasattr(video_processor, 'extract_frames_with_scenes') and video_processor.scene_detector:
            logger.info("Using scene detection during frame extraction")
            frames, scenes = video_processor.extract_frames_with_scenes(
                str(file_path),
                str(frames_dir)
            )
            
            # Enrich frames with scene context
            if scenes:
                logger.info(f"Enriching {len(frames)} frames with {len(scenes)} scenes")
                enriched_frames = video_processor.enrich_frames_with_scene_context(frames, scenes)
            else:
                logger.warning("No scenes detected, using frames without scene context")
                enriched_frames = [(frame, None) for frame in frames]
        else:
            if not hasattr(video_processor, 'extract_frames_with_scenes'):
                logger.warning("Scene detection method not available - using regular frame extraction")
            elif not video_processor.scene_detector:
                logger.warning("Scene detector not initialized - using regular frame extraction")
            
            frames = video_processor.extract_frames(
                str(file_path),
                str(frames_dir)
            )
            enriched_frames = [(frame, None) for frame in frames]
        
        frame_duration = time.time() - frame_start
        frame_count = len(enriched_frames)
        logger.info(f"Frame extraction completed: {frame_count} frames in {frame_duration:.1f}s")
        
        # Process subtitles - First check if video has embedded subtitles or external subtitle files
        subtitle_start = time.time()
        dialogue = []
        
        # Look for external subtitle files first
        subtitle_files = []
        for ext in ['.srt', '.vtt', '.ass', '.ssa', '.sub']:
            potential_subtitle = file_path.with_suffix(ext)
            if potential_subtitle.exists():
                subtitle_files.append(str(potential_subtitle))
        
        if subtitle_files:
            # Process external subtitle files
            for subtitle_file in subtitle_files:
                logger.info(f"Processing external subtitle file: {subtitle_file}")
                dialogue.extend(subtitle_processor.process_subtitle_file(subtitle_file))
        else:
            # Check for embedded subtitles in video file
            try:
                tracks = subtitle_processor.detect_subtitle_tracks(str(file_path))
                if tracks:
                    logger.info(f"Found {len(tracks)} embedded subtitle tracks")
                    # Extract first subtitle track to temporary file
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix='.srt', delete=False) as temp_file:
                        temp_subtitle_path = temp_file.name
                    
                    try:
                        subtitle_processor.extract_embedded_subtitles(
                            str(file_path), temp_subtitle_path, tracks[0].track_id
                        )
                        dialogue = subtitle_processor.process_subtitle_file(temp_subtitle_path)
                        logger.info(f"Extracted and processed embedded subtitles: {len(dialogue)} entries")
                    finally:
                        # Clean up temp file
                        Path(temp_subtitle_path).unlink(missing_ok=True)
                else:
                    logger.info(f"No subtitles found for {file_path}")
            except Exception as e:
                logger.warning(f"Subtitle processing failed for {file_path}: {e}")
        
        subtitle_duration = time.time() - subtitle_start
        logger.info(f"Subtitle processing completed: {len(dialogue)} dialogue items in {subtitle_duration:.1f}s")
        
        # Generate embeddings
        embedding_start = time.time()
        clip_encoder = model_manager.get_clip_encoder()
        text_encoder = model_manager.get_text_encoder()
        
        # Process frames and store embeddings with scene context
        for frame_info, scene_context in enriched_frames:
            embedding = clip_encoder.encode_image(frame_info.frame_path)
            
            # Create rich metadata for frame
            frame_metadata = {
                **base_metadata,
                'type': 'frame',
                'timestamp_ms': frame_info.timestamp_ms,
                'frame_path': frame_info.frame_path,
            }
            
            # Enrich with scene context
            if scene_context:
                logger.debug(f"Scene context for frame {frame_info.timestamp_ms}ms: {scene_context}")
            else:
                logger.debug(f"No scene context for frame {frame_info.timestamp_ms}ms")
                
            frame_metadata = vector_db._enrich_metadata_with_scene_context(
                frame_metadata, scene_context
            )
            
            if scene_context:
                logger.debug(f"Enhanced metadata keys: {list(frame_metadata.keys())}")
            
            # Generate unique vector ID
            vector_id = f"frame_{file_path.stem}_{frame_info.timestamp_ms}"
            
            # Store in ChromaDB
            vector_db.add_image_embedding(
                embedding=embedding,
                metadata=frame_metadata,
                vector_id=vector_id
            )
        
        # Process dialogue and store embeddings
        dialogue_count = 0
        for dialogue_item in dialogue:
            embedding = text_encoder.encode_text(dialogue_item.text)
            
            # Create rich metadata for dialogue
            dialogue_metadata = {
                **base_metadata,
                'type': 'dialogue',
                'start_time_ms': dialogue_item.start_time_ms,
                'end_time_ms': dialogue_item.end_time_ms,
                'text_content': dialogue_item.text,
                'speaker': dialogue_item.speaker or 'Unknown',
            }
            
            # Generate unique vector ID
            vector_id = f"dialogue_{file_path.stem}_{dialogue_item.start_time_ms}"
            
            # Store in ChromaDB
            vector_db.add_text_embedding(
                embedding=embedding,
                metadata=dialogue_metadata,
                text_content=dialogue_item.text,
                vector_id=vector_id
            )
            
            dialogue_count += 1
        
        embedding_duration = time.time() - embedding_start
        logger.info(f"Embedding generation completed: {frame_count} images + {dialogue_count} texts in {embedding_duration:.1f}s")
        
        # Mark as completed
        processing_duration = time.time() - processing_start
        create_processing_marker(file_path, 'completed')
        
        logger.info(f"Successfully processed {file_path.name} - Total time: {processing_duration:.1f}s")
        logger.info(f"  - Frame extraction: {frame_duration:.1f}s")
        logger.info(f"  - Subtitle processing: {subtitle_duration:.1f}s")
        logger.info(f"  - Embedding generation: {embedding_duration:.1f}s")
        
    except Exception as e:
        # Mark as failed
        create_processing_marker(file_path, 'failed')
        raise


if __name__ == '__main__':
    cli()