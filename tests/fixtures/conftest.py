"""Pytest configuration and fixtures.

This module contains shared pytest fixtures and configuration
for the Media Vectorizer test suite.
"""

import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config.settings import Settings
from tests.fixtures.test_media_generator import TestVideoGenerator


@pytest.fixture(scope="session")
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files.
    
    Yields:
        Path to temporary directory
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture(scope="session")
def test_settings(temp_dir: Path) -> Settings:
    """Create test settings configuration.
    
    Args:
        temp_dir: Temporary directory path
        
    Returns:
        Test settings instance
    """
    # Override settings for testing
    settings = Settings()
    settings.testing = True
    settings.debug = True
    settings.database.url = "sqlite:///:memory:"
    settings.processing.media_path = temp_dir / "media"
    settings.processing.frames_path = temp_dir / "frames"
    settings.models.model_cache_dir = temp_dir / "models"
    settings.vector_db.persist_directory = temp_dir / "chroma"
    
    # Create directories
    settings.processing.media_path.mkdir(exist_ok=True)
    settings.processing.frames_path.mkdir(exist_ok=True)
    settings.models.model_cache_dir.mkdir(exist_ok=True)
    settings.vector_db.persist_directory.mkdir(exist_ok=True)
    
    return settings


@pytest.fixture
def mock_redis():
    """Create mock Redis client.
    
    Returns:
        Mock Redis client
    """
    return Mock()


@pytest.fixture
def sample_video_path(temp_dir: Path) -> Path:
    """Create path for sample video file.
    
    Args:
        temp_dir: Temporary directory path
        
    Returns:
        Path to sample video file location
    """
    return temp_dir / "sample_video.mp4"


@pytest.fixture
def sample_image_path(temp_dir: Path) -> Path:
    """Create path for sample image file.
    
    Args:
        temp_dir: Temporary directory path
        
    Returns:
        Path to sample image file location
    """
    return temp_dir / "sample_image.jpg"


@pytest.fixture(scope="session")
def test_video_file() -> Generator[str, None, None]:
    """Create a test video file for integration testing."""
    import os
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, "integration_test_video.mp4")
    
    try:
        # Create test video
        TestVideoGenerator.create_simple_video(
            output_path=video_path,
            width=640,
            height=480,
            fps=30,
            duration_seconds=3
        )
        yield video_path
    finally:
        # Cleanup
        if os.path.exists(video_path):
            os.remove(video_path)
        if os.path.exists(temp_dir):
            os.rmdir(temp_dir)


@pytest.fixture(scope="session")
def test_scene_video_file() -> Generator[str, None, None]:
    """Create a test video file with scene changes for scene detection testing."""
    import os
    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, "scene_test_video.mp4")
    
    try:
        # Create test video with scene changes
        TestVideoGenerator.create_scene_change_video(
            output_path=video_path,
            scene_duration=1.0,
            num_scenes=3,
            width=640,
            height=480,
            fps=30
        )
        yield video_path
    finally:
        # Cleanup
        if os.path.exists(video_path):
            os.remove(video_path)
        if os.path.exists(temp_dir):
            os.rmdir(temp_dir)