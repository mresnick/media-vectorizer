"""Unit tests for logging utilities.

This module contains unit tests for the logging configuration
and utility functions.
"""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils.logging import get_logger, setup_logging, LoggerMixin


class TestLoggingUtilities:
    """Test cases for logging utilities."""
    
    def test_get_logger_returns_logger_instance(self):
        """Test that get_logger returns a logger instance."""
        logger = get_logger("test_module")
        assert isinstance(logger, logging.Logger)
        assert logger.name == "test_module"
    
    def test_setup_logging_with_defaults(self):
        """Test setup_logging with default configuration."""
        logger = setup_logging()
        assert isinstance(logger, logging.Logger)
        assert logger.level == logging.INFO  # Default level
    
    def test_setup_logging_with_custom_level(self):
        """Test setup_logging with custom log level."""
        logger = setup_logging(level="DEBUG")
        assert logger.level == logging.DEBUG
    
    def test_setup_logging_with_file_output(self, tmp_path: Path):
        """Test setup_logging with file output."""
        log_file = tmp_path / "test.log"
        logger = setup_logging(log_file=log_file)
        
        # Check that file handler was added
        file_handlers = [
            h for h in logger.handlers 
            if isinstance(h, logging.FileHandler)
        ]
        assert len(file_handlers) == 1
        assert file_handlers[0].baseFilename == str(log_file)
    
    def test_logger_mixin_provides_logger_property(self):
        """Test that LoggerMixin provides logger property."""
        class TestClass(LoggerMixin):
            pass
        
        instance = TestClass()
        assert hasattr(instance, 'logger')
        assert isinstance(instance.logger, logging.Logger)
        assert instance.logger.name.endswith('TestClass')


class TestLoggerMixin:
    """Test cases for LoggerMixin class."""
    
    def test_logger_property_returns_correct_name(self):
        """Test that logger property returns correctly named logger."""
        class MyProcessor(LoggerMixin):
            pass
        
        processor = MyProcessor()
        expected_name = f"{MyProcessor.__module__}.MyProcessor"
        assert processor.logger.name == expected_name
    
    def test_logger_property_is_cached(self):
        """Test that logger property returns the same instance."""
        class MyProcessor(LoggerMixin):
            pass
        
        processor = MyProcessor()
        logger1 = processor.logger
        logger2 = processor.logger
        assert logger1 is logger2