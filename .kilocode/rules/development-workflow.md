# Media Vectorizer - Development Workflow Rules

## Overview
This document defines the complete development workflow that agents must follow when working on the Media Vectorizer project. It ensures consistent, high-quality development practices and thorough testing.

## Pre-Development Phase

### 1. Project Understanding
Before starting any development work, agents must:

1. **Read Core Documentation**
   - Review [`ARCHITECTURE.md`](../../ARCHITECTURE.md) to understand system design
   - Study [`IMPLEMENTATION_PLAN.md`](../../IMPLEMENTATION_PLAN.md) for technical details
   - Understand project structure and component relationships

2. **Review Existing Codebase**
   - Use `list_code_definition_names` tool to understand existing modules
   - Read relevant source files to understand current implementation
   - Identify dependencies and integration points

3. **Understand Task Context**
   - Clarify specific requirements and acceptance criteria
   - Identify which components will be affected
   - Determine testing scope and validation requirements

### 2. Planning Phase
1. **Break Down the Task**
   - Identify all files that need to be created or modified
   - Plan the implementation sequence
   - Consider error handling and edge cases

2. **Identify Dependencies**
   - Check for required external libraries
   - Verify database schema requirements
   - Ensure configuration needs are met

## Development Phase

### 3. Environment Setup
1. **Verify Project Structure**
   - Ensure all required directories exist
   - Check that configuration files are in place
   - Validate that dependencies are properly defined

2. **Follow Naming Conventions**
   - Adhere to conventions in [`formatting-and-naming.md`](formatting-and-naming.md)
   - Use consistent file and variable naming
   - Follow Python PEP 8 standards

### 4. Implementation Process
1. **Create Core Implementation**
   - Write clean, well-documented code
   - Include comprehensive docstrings
   - Add appropriate type hints
   - Handle errors gracefully

2. **Follow Code Standards**
   ```python
   # Example of proper implementation structure
   import logging
   from typing import List, Optional
   
   logger = logging.getLogger(__name__)
   
   class VideoProcessor:
       """Handles video file processing and frame extraction."""
       
       def __init__(self, config: ProcessingConfig):
           """Initialize processor with configuration."""
           self.config = config
           logger.info("VideoProcessor initialized")
       
       def extract_frames(self, video_path: str) -> List[str]:
           """Extract frames from video file.
           
           Args:
               video_path: Path to input video file
               
           Returns:
               List of extracted frame file paths
               
           Raises:
               VideoProcessingError: If extraction fails
           """
           try:
               # Implementation here
               logger.info(f"Extracting frames from {video_path}")
               return frame_paths
           except Exception as e:
               logger.error(f"Frame extraction failed: {e}")
               raise VideoProcessingError(f"Failed to extract frames: {e}")
   ```

3. **Configuration Management**
   - Use environment variables for configuration
   - Provide sensible defaults
   - Document all configuration options

## Testing Phase

### 5. Test Implementation
1. **Create Unit Tests**
   - Write tests for all public methods
   - Test both success and failure scenarios
   - Use descriptive test names
   
   ```python
   # tests/unit/test_processors/test_video_processor.py
   import pytest
   from unittest.mock import Mock, patch
   from src.processors.video_processor import VideoProcessor
   
   class TestVideoProcessor:
       def test_extract_frames_with_valid_video(self):
           """Test frame extraction with valid video file."""
           processor = VideoProcessor(config=Mock())
           result = processor.extract_frames("test_video.mp4")
           assert isinstance(result, list)
           assert len(result) > 0
       
       def test_extract_frames_with_invalid_path(self):
           """Test frame extraction raises error with invalid path."""
           processor = VideoProcessor(config=Mock())
           with pytest.raises(VideoProcessingError):
               processor.extract_frames("nonexistent.mp4")
   ```

2. **Create Integration Tests**
   - Test component interactions
   - Verify end-to-end workflows
   - Test with realistic data

3. **Add Fixtures and Test Data**
   - Create sample media files for testing
   - Use consistent test data across tests
   - Clean up test artifacts

### 6. Test Execution
1. **Run Unit Tests**
   ```bash
   # Execute unit tests
   python -m pytest tests/unit/ -v
   
   # Check coverage
   python -m pytest tests/unit/ --cov=src --cov-report=html
   ```

2. **Run Integration Tests**
   ```bash
   # Execute integration tests
   python -m pytest tests/integration/ -v
   ```

3. **Validate Test Results**
   - Ensure all tests pass
   - Verify adequate test coverage (>80%)
   - Check for any warnings or deprecation notices

## Quality Assurance Phase

### 7. Code Quality Checks
1. **Linting and Formatting**
   ```bash
   # Format code with Black
   black src/ tests/
   
   # Sort imports with isort
   isort src/ tests/
   
   # Run flake8 linting
   flake8 src/ tests/
   
   # Type checking with mypy
   mypy src/
   ```

2. **Security Scanning**
   ```bash
   # Check for security vulnerabilities
   bandit -r src/
   
   # Check dependencies for known vulnerabilities
   safety check
   ```

### 8. Documentation Updates
1. **Update Code Documentation**
   - Ensure all functions have proper docstrings
   - Update type hints and parameter descriptions
   - Add usage examples where appropriate

2. **Update Project Documentation**
   - Update relevant sections in ARCHITECTURE.md if needed
   - Add new components to IMPLEMENTATION_PLAN.md
   - Document any new configuration options

## Validation Phase

### 9. Manual Testing
1. **Functional Testing**
   - Test the implemented feature manually
   - Verify it works with real data
   - Check error handling with invalid inputs

2. **Performance Testing**
   - Measure processing times for typical workloads
   - Check memory usage patterns
   - Validate scalability with larger datasets

### 10. Integration Validation
1. **Component Integration**
   - Verify the new component integrates properly
   - Test with existing components
   - Ensure no regressions in existing functionality

2. **API Testing** (if applicable)
   ```bash
   # Start the API server
   uvicorn src.api.main:app --reload
   
   # Test endpoints with curl or httpie
   curl -X POST "http://localhost:8000/search/text" \
        -H "Content-Type: application/json" \
        -d '{"query": "test search", "limit": 5}'
   ```

## Deployment Preparation

### 11. Environment Testing
1. **Docker Testing**
   ```bash
   # Build Docker image
   docker build -t media-vectorizer .
   
   # Test with docker-compose
   docker-compose up -d
   docker-compose logs
   ```

2. **Configuration Validation**
   - Test with different configuration settings
   - Verify environment variable handling
   - Check default value behavior

### 12. Documentation Finalization
1. **Update README** (if needed)
   - Add new features to feature list
   - Update installation instructions
   - Include new usage examples

2. **Create Migration Notes** (if applicable)
   - Document any breaking changes
   - Provide upgrade instructions
   - Note new dependencies

## Error Handling and Iteration

### 13. Issue Resolution
When tests fail or issues are discovered:

1. **Analyze the Problem**
   - Review test output and error messages
   - Use debugging tools to understand the issue
   - Check logs for additional context

2. **Fix and Retest**
   - Implement the fix
   - Re-run affected tests
   - Verify the fix doesn't break other functionality

3. **Update Tests** (if needed)
   - Add tests for the bug that was fixed
   - Update existing tests if requirements changed
   - Ensure edge cases are covered

### 14. Continuous Improvement
1. **Code Review Checklist**
   - [ ] Code follows project conventions
   - [ ] All tests pass
   - [ ] Documentation is updated
   - [ ] Error handling is comprehensive
   - [ ] Performance is acceptable
   - [ ] Security considerations are addressed

2. **Refactoring Opportunities**
   - Identify code duplication
   - Look for performance improvements
   - Consider maintainability enhancements

## Specific Workflow for Media Vectorizer Components

### Video Processing Components
1. **Test with Multiple Formats**
   - Verify support for MKV, MP4, AVI, MOV, WMV, FLV
   - Test with different resolutions and codecs
   - Handle corrupted or invalid files gracefully

2. **Performance Validation**
   - Measure frame extraction speed
   - Monitor memory usage during processing
   - Test with large video files

### AI Model Components
1. **Model Loading Tests**
   - Verify CLIP and sentence transformer models load correctly
   - Test with different model variants
   - Handle model download failures

2. **Embedding Quality**
   - Validate embedding dimensions
   - Test similarity calculations
   - Verify normalization is applied

### Database Components
1. **Schema Validation**
   - Test database migrations
   - Verify foreign key constraints
   - Test with sample data

2. **Performance Testing**
   - Test query performance with large datasets
   - Verify index effectiveness
   - Test concurrent access patterns

### API Components
1. **Endpoint Testing**
   - Test all HTTP methods and status codes
   - Verify request/response schemas
   - Test error handling and validation

2. **Load Testing**
   - Test with concurrent requests
   - Verify response times under load
   - Test rate limiting if implemented

## Completion Criteria

Before considering a task complete, ensure:

1. **All Tests Pass**
   - Unit tests: 100% pass rate
   - Integration tests: 100% pass rate
   - Code coverage: >80%

2. **Quality Gates Met**
   - No linting errors
   - No security vulnerabilities
   - Documentation is complete

3. **Functional Validation**
   - Feature works as specified
   - Error handling is robust
   - Performance is acceptable

4. **Integration Verified**
   - No regressions in existing functionality
   - New component integrates properly
   - Configuration is properly handled

This workflow ensures that all development work on the Media Vectorizer project maintains high quality standards and follows consistent practices.