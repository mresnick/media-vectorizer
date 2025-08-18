"""
Integration test for video processing and embedding generation pipeline.

This test validates the complete workflow from video file processing
to embedding generation using the CLIP model.
"""

import os
import tempfile
import pytest
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from unittest.mock import Mock, patch

try:
    import cv2
except ImportError:
    cv2 = None

from src.processors.video_processor import VideoProcessor
from src.models.clip_encoder import CLIPEncoder
from src.models.config import CLIPConfig, CLIPModelVariant
from src.database.vector_db import VectorDatabase
from src.database.vector_config import create_default_config
from tests.fixtures.test_media_generator import TestVideoGenerator


@pytest.mark.integration
class TestVideoEmbeddingPipeline:
    """Integration tests for the complete video processing and embedding pipeline."""

    @pytest.fixture(scope="class")
    def test_video_file(self) -> str:
        """Create a simple test video file using OpenCV."""
        if cv2 is None:
            pytest.skip("OpenCV not available for video generation")
        
        # Create temporary directory for test video
        temp_dir = tempfile.mkdtemp()
        video_path = os.path.join(temp_dir, "test_video.mp4")
        
        # Video properties
        width, height = 640, 480
        fps = 30
        duration_seconds = 3
        
        # Create test video
        TestVideoGenerator.create_simple_video(
            output_path=video_path,
            width=width,
            height=height,
            fps=fps,
            duration_seconds=duration_seconds
        )
        
        yield video_path
        
        # Cleanup
        if os.path.exists(video_path):
            os.remove(video_path)
        os.rmdir(temp_dir)

    @pytest.fixture
    def video_processor(self) -> VideoProcessor:
        """Create video processor instance."""
        config = {
            "frame_interval_seconds": 1.0,  # Extract every second
            "frame_width": 640,
            "frame_height": 480,
            "frame_quality": 85,
            "min_duration_seconds": 1  # Allow short test videos
        }
        return VideoProcessor(config=config)

    @pytest.fixture
    def clip_encoder(self) -> CLIPEncoder:
        """Create CLIP encoder instance."""
        config = CLIPConfig(
            model_name=CLIPModelVariant.VIT_B_32,  # Use smallest CLIP model for testing
            device="cpu",  # Use CPU for testing
            batch_size=4,
            normalize_embeddings=True,
            cache_embeddings=False  # Disable caching for clean tests
        )
        return CLIPEncoder(config)

    @pytest.fixture
    def vector_db(self) -> VectorDatabase:
        """Create mocked vector database instance for integration testing."""
        # Create a mock ChromaDB client
        mock_client = Mock()
        mock_client.heartbeat.return_value = True
        
        # Create mock collections for images and text
        mock_image_collection = Mock()
        mock_text_collection = Mock()
        
        # Mock collection behaviors
        mock_image_collection.count.return_value = 0
        mock_text_collection.count.return_value = 0
        
        stored_embeddings = {}
        stored_metadata = {}
        next_id = 1
        
        def mock_add(embeddings=None, metadatas=None, ids=None, **kwargs):
            """Mock the add method to store embeddings."""
            nonlocal next_id
            if ids is None:
                ids = [f"mock-id-{next_id + i}" for i in range(len(embeddings))]
                next_id += len(embeddings)
            
            for i, (embedding, metadata, vector_id) in enumerate(zip(embeddings, metadatas, ids)):
                stored_embeddings[vector_id] = embedding
                stored_metadata[vector_id] = metadata
            return ids
        
        def mock_query(query_embeddings=None, n_results=10, **kwargs):
            """Mock the query method to return similar embeddings."""
            # Return stored embeddings with mock similarity scores
            ids = list(stored_embeddings.keys())[:n_results]
            distances = [0.1 + i * 0.05 for i in range(len(ids))]  # Mock distances
            metadatas = [stored_metadata.get(id_, {}) for id_ in ids]
            
            return {
                "ids": [ids],
                "distances": [distances],
                "metadatas": [metadatas]
            }
        
        mock_image_collection.add = mock_add
        mock_image_collection.query = mock_query
        mock_text_collection.add = mock_add
        mock_text_collection.query = mock_query
        
        def mock_get_or_create_collection(name, **kwargs):
            """Mock collection creation."""
            if "image" in name.lower():
                return mock_image_collection
            else:
                return mock_text_collection
        
        mock_client.get_or_create_collection = mock_get_or_create_collection
        
        # Create a real VectorDatabase instance but mock its ChromaDB client
        temp_dir = tempfile.mkdtemp()
        config = create_default_config(temp_dir)
        
        with patch('src.database.vector_db.chromadb.PersistentClient', return_value=mock_client):
            db = VectorDatabase(config)
            db.initialize()
            yield db
            
        # Cleanup
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except Exception:
            pass

    def test_video_file_creation(self, test_video_file: str):
        """Test that the test video file is created successfully."""
        assert os.path.exists(test_video_file)
        assert os.path.getsize(test_video_file) > 0
        
        # Verify it's a valid video file
        if cv2 is not None:
            cap = cv2.VideoCapture(test_video_file)
            assert cap.isOpened()
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            assert frame_count > 0
            cap.release()

    def test_video_frame_extraction(
        self, 
        test_video_file: str, 
        video_processor: VideoProcessor
    ):
        """Test frame extraction from video file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Extract frames
            frame_info_list = video_processor.extract_frames(
                video_path=test_video_file,
                output_dir=temp_dir
            )
            
            # Verify frames were extracted
            assert len(frame_info_list) > 0
            assert len(frame_info_list) >= 2  # Should have multiple frames
            
            # Verify frame files exist and are valid images
            for frame_info in frame_info_list:
                assert os.path.exists(frame_info.frame_path)
                assert os.path.getsize(frame_info.frame_path) > 0
                assert frame_info.frame_path.endswith('.jpg')
                assert frame_info.timestamp_ms >= 0
                assert frame_info.frame_number >= 0

    def test_image_embedding_generation(
        self, 
        test_video_file: str,
        video_processor: VideoProcessor,
        clip_encoder: CLIPEncoder
    ):
        """Test generating embeddings from extracted frames."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Extract frames
            frame_info_list = video_processor.extract_frames(
                video_path=test_video_file,
                output_dir=temp_dir
            )
            
            # Generate embeddings for each frame
            embeddings = []
            for frame_info in frame_info_list[:3]:  # Test first 3 frames
                embedding = clip_encoder.encode_image(frame_info.frame_path)
                embeddings.append(embedding)
                
                # Verify embedding properties
                assert isinstance(embedding, np.ndarray)
                assert embedding.shape == (512,)  # CLIP ViT-B/32 embedding size
                assert np.isfinite(embedding).all()  # No NaN or inf values
                
                # Verify embedding is normalized (L2 norm ≈ 1)
                norm = np.linalg.norm(embedding)
                assert abs(norm - 1.0) < 0.01
            
            # Verify embeddings are different (frames have visual differences)
            assert len(embeddings) >= 2
            if len(embeddings) >= 2:
                similarity = np.dot(embeddings[0], embeddings[1])
                # Embeddings should be similar but not identical
                assert 0.5 < similarity < 0.99

    def test_complete_pipeline_with_database(
        self,
        test_video_file: str,
        video_processor: VideoProcessor,
        clip_encoder: CLIPEncoder,
        vector_db: VectorDatabase
    ):
        """Test the complete pipeline: video -> frames -> embeddings -> database."""
        video_filename = os.path.basename(test_video_file)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Step 1: Extract frames
            frame_info_list = video_processor.extract_frames(
                video_path=test_video_file,
                output_dir=temp_dir
            )
            assert len(frame_info_list) > 0
            
            # Step 2: Generate embeddings and store in database
            stored_ids = []
            for i, frame_info in enumerate(frame_info_list[:3]):  # Limit for testing
                # Generate embedding
                embedding = clip_encoder.encode_image(frame_info.frame_path)
                
                # Prepare metadata
                metadata = {
                    "video_file": video_filename,
                    "frame_number": frame_info.frame_number,
                    "frame_path": os.path.basename(frame_info.frame_path),
                    "timestamp_ms": frame_info.timestamp_ms,
                    "timestamp_seconds": frame_info.timestamp_seconds,
                    "type": "video_frame",
                    "confidence_score": frame_info.confidence_score
                }
                
                # Store in vector database
                vector_id = vector_db.add_image_embedding(
                    embedding=embedding,
                    metadata=metadata
                )
                stored_ids.append(vector_id)
            
            # Step 3: Verify data was stored
            assert len(stored_ids) > 0
            
            # Step 4: Test similarity search
            # Use the first embedding as query
            first_frame_info = frame_info_list[0]
            first_embedding = clip_encoder.encode_image(first_frame_info.frame_path)
            search_results = vector_db.search_images(
                query_embedding=first_embedding,
                k=3
            )
            
            # Verify search results
            assert len(search_results) > 0
            assert len(search_results) <= 3
            
            # Verify the first result is the exact match (or very close)
            best_result = search_results[0]
            assert best_result["metadata"]["video_file"] == video_filename
            assert best_result["metadata"]["type"] == "video_frame"
            assert "similarity" in best_result
            assert best_result["similarity"] >= 0.9  # Should be very similar to itself

    def test_error_handling(
        self,
        video_processor: VideoProcessor,
        clip_encoder: CLIPEncoder
    ):
        """Test error handling for invalid inputs."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test with non-existent video file
            with pytest.raises(Exception):  # Should raise FileNotFoundError or similar
                video_processor.extract_frames(
                    video_path="nonexistent_video.mp4",
                    output_dir=temp_dir
                )
            
            # Test with non-existent image file
            with pytest.raises(Exception):  # Should raise CLIPEncodingError or similar
                clip_encoder.encode_image("nonexistent_image.jpg")

    def test_pipeline_performance_metrics(
        self,
        test_video_file: str,
        video_processor: VideoProcessor,
        clip_encoder: CLIPEncoder
    ):
        """Test basic performance metrics of the pipeline."""
        import time
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Measure frame extraction time
            start_time = time.time()
            frame_info_list = video_processor.extract_frames(
                video_path=test_video_file,
                output_dir=temp_dir
            )
            extraction_time = time.time() - start_time
            
            # Measure embedding generation time
            start_time = time.time()
            embeddings = []
            for frame_info in frame_info_list[:3]:
                embedding = clip_encoder.encode_image(frame_info.frame_path)
                embeddings.append(embedding)
            encoding_time = time.time() - start_time
            
            # Basic performance assertions (adjust based on expected performance)
            assert extraction_time < 30  # Should complete within 30 seconds
            assert encoding_time < 60   # Should complete within 60 seconds
            assert len(frame_info_list) > 0
            assert len(embeddings) > 0
            
            # Log performance metrics for reference
            print(f"\nPerformance Metrics:")
            print(f"Frame extraction: {extraction_time:.2f}s for {len(frame_info_list)} frames")
            print(f"Embedding generation: {encoding_time:.2f}s for {len(embeddings)} frames")
            print(f"Average time per frame: {encoding_time/len(embeddings):.2f}s")

    def test_video_metadata_extraction(
        self,
        test_video_file: str,
        video_processor: VideoProcessor
    ):
        """Test video metadata extraction."""
        metadata = video_processor.extract_metadata(test_video_file)
        
        # Verify metadata properties
        assert metadata.duration_ms > 0
        assert metadata.width == 640
        assert metadata.height == 480
        assert metadata.fps > 0
        assert metadata.file_size_bytes > 0
        assert metadata.codec is not None
        
        # Verify derived properties
        assert metadata.duration_seconds > 0
        assert metadata.aspect_ratio > 0
        assert metadata.resolution_string == "640x480"

    def test_embedding_similarity_consistency(
        self,
        test_video_file: str,
        video_processor: VideoProcessor,
        clip_encoder: CLIPEncoder
    ):
        """Test that similar frames produce similar embeddings."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Extract frames
            frame_info_list = video_processor.extract_frames(
                video_path=test_video_file,
                output_dir=temp_dir
            )
            
            if len(frame_info_list) >= 2:
                # Get embeddings for consecutive frames
                emb1 = clip_encoder.encode_image(frame_info_list[0].frame_path)
                emb2 = clip_encoder.encode_image(frame_info_list[1].frame_path)
                
                # Calculate similarity
                similarity = clip_encoder.calculate_similarity(emb1, emb2)
                
                # Consecutive frames should be reasonably similar
                assert similarity > 0.7, f"Consecutive frames too dissimilar: {similarity}"
                assert similarity < 1.0, f"Consecutive frames identical: {similarity}"


@pytest.mark.integration
class TestVideoEmbeddingPipelineExtended:
    """Extended integration tests with more complex scenarios."""

    def test_batch_processing_efficiency(self):
        """Test that batch processing is more efficient than individual processing."""
        # This could be implemented to test batch vs individual processing
        # when batch methods are available
        pass

    def test_memory_usage_stability(self):
        """Test that memory usage remains stable during processing."""
        # This could be implemented to monitor memory usage
        # during long processing sessions
        pass

    def test_concurrent_processing(self):
        """Test concurrent processing of multiple videos."""
        # This could be implemented to test thread safety
        # and concurrent processing capabilities
        pass