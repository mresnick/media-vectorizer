#!/usr/bin/env python3
"""
ChromaDB Content Dumper
=======================
This script dumps all contents from ChromaDB collections to help analyze the stored data.
Usage: python scripts/dump_chromadb.py [--limit N] [--collection COLLECTION_NAME]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("ChromaDB not available. Install with: pip install chromadb")


def format_metadata(metadata: Dict[str, Any], indent: int = 4) -> str:
    """Format metadata dictionary for readable display."""
    lines = []
    for key, value in metadata.items():
        spaces = " " * indent
        lines.append(f"{spaces}{key}: {value}")
    return "\n".join(lines)


def format_timestamp(timestamp_ms: Optional[int]) -> str:
    """Format timestamp in milliseconds to readable time."""
    if timestamp_ms is None:
        return "N/A"
    
    total_seconds = timestamp_ms // 1000
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return f"{minutes}:{seconds:02d} ({timestamp_ms}ms)"


def dump_collection(collection, collection_name: str, limit: Optional[int] = None) -> None:
    """Dump all contents of a ChromaDB collection."""
    print(f"\n{'='*60}")
    print(f"COLLECTION: {collection_name}")
    print(f"{'='*60}")
    
    total_count = collection.count()
    print(f"Total embeddings: {total_count}")
    
    if total_count == 0:
        print("  (No data in collection)")
        return
    
    # Determine limit
    query_limit = limit if limit else total_count
    query_limit = min(query_limit, total_count)
    
    print(f"Showing: {query_limit} records")
    print("-" * 60)
    
    # Get all data
    try:
        include_list = ["metadatas"]
        if collection_name == "media_text":
            include_list.append("documents")
        
        results = collection.get(
            limit=query_limit,
            include=include_list
        )
        
        if not results["ids"]:
            print("  (No results returned)")
            return
            
        # Display each record
        for i, record_id in enumerate(results["ids"]):
            print(f"\nRecord {i+1}/{len(results['ids'])}")
            print(f"ID: {record_id}")
            
            # Show metadata
            if results["metadatas"] and i < len(results["metadatas"]):
                metadata = results["metadatas"][i]
                print("METADATA:")
                
                # Group metadata by type
                basic_fields = {}
                scene_fields = {}
                other_fields = {}
                
                for key, value in metadata.items():
                    if key in ['timestamp_ms', 'frame_number', 'type', 'series_name', 'episode_title', 'file_path', 'frame_path']:
                        basic_fields[key] = value
                    elif 'scene' in key.lower():
                        scene_fields[key] = value
                    else:
                        other_fields[key] = value
                
                # Display basic info
                if basic_fields:
                    print("  Basic Info:")
                    if 'timestamp_ms' in basic_fields:
                        print(f"    timestamp: {format_timestamp(basic_fields.get('timestamp_ms'))}")
                    for key, value in basic_fields.items():
                        if key != 'timestamp_ms':
                            print(f"    {key}: {value}")
                
                # Display scene info
                if scene_fields:
                    print("  Scene Info:")
                    if 'scene_id' in scene_fields:
                        print(f"    scene_id: {scene_fields['scene_id']}")
                    if 'scene_start_ms' in scene_fields and 'scene_end_ms' in scene_fields:
                        start = format_timestamp(scene_fields['scene_start_ms'])
                        end = format_timestamp(scene_fields['scene_end_ms'])
                        print(f"    scene_time: {start} - {end}")
                    for key, value in scene_fields.items():
                        if key not in ['scene_id', 'scene_start_ms', 'scene_end_ms']:
                            print(f"    {key}: {value}")
                
                # Display other fields
                if other_fields:
                    print("  Other Fields:")
                    for key, value in other_fields.items():
                        print(f"    {key}: {value}")
            
            # Show document content for text collection
            if collection_name == "media_text" and "documents" in results and i < len(results["documents"]):
                document = results["documents"][i]
                if document:
                    # Truncate long text
                    display_text = document[:200] + "..." if len(document) > 200 else document
                    print(f"DOCUMENT: {display_text}")
            
            print("-" * 40)
    
    except Exception as e:
        print(f"Error querying collection: {e}")


def analyze_scenes(collection) -> None:
    """Analyze and summarize scene information."""
    print(f"\n{'='*60}")
    print("SCENE ANALYSIS")
    print(f"{'='*60}")
    
    try:
        # Get all records to analyze scenes
        results = collection.get(include=["metadatas"])
        
        scenes = {}
        frames_per_scene = {}
        
        for metadata in results["metadatas"]:
            if metadata and "scene_id" in metadata:
                scene_id = metadata["scene_id"]
                
                # Count frames per scene
                frames_per_scene[scene_id] = frames_per_scene.get(scene_id, 0) + 1
                
                # Collect scene info
                if scene_id not in scenes:
                    scenes[scene_id] = {
                        'start_ms': metadata.get('scene_start_ms', 0),
                        'end_ms': metadata.get('scene_end_ms', 0),
                        'duration_ms': metadata.get('scene_duration_ms', 0),
                        'confidence': metadata.get('scene_confidence', 1.0),
                    }
        
        print(f"Total unique scenes: {len(scenes)}")
        print(f"Total frames with scene data: {sum(frames_per_scene.values())}")
        print()
        
        if scenes:
            print("SCENE BREAKDOWN:")
            print("-" * 40)
            
            # Sort scenes by start time
            sorted_scenes = sorted(scenes.items(), key=lambda x: x[1]['start_ms'])
            
            for scene_id, scene_info in sorted_scenes:
                start_time = format_timestamp(scene_info['start_ms'])
                end_time = format_timestamp(scene_info['end_ms'])
                duration_s = scene_info['duration_ms'] // 1000
                frame_count = frames_per_scene.get(scene_id, 0)
                
                print(f"Scene {scene_id}:")
                print(f"  Time: {start_time} - {end_time} ({duration_s}s)")
                print(f"  Confidence: {scene_info['confidence']:.2f}")
                print(f"  Frames: {frame_count}")
                print()
    
    except Exception as e:
        print(f"Error analyzing scenes: {e}")


def main():
    parser = argparse.ArgumentParser(description="Dump ChromaDB collection contents")
    parser.add_argument("--chroma-path", default="./chroma", help="Path to ChromaDB directory")
    parser.add_argument("--limit", type=int, help="Limit number of records to show")
    parser.add_argument("--collection", help="Specific collection name to dump")
    parser.add_argument("--no-scenes", action="store_true", help="Skip scene analysis")
    parser.add_argument("--json", action="store_true", help="Output as JSON format")
    
    args = parser.parse_args()
    
    if not CHROMADB_AVAILABLE:
        return 1
    
    # Check if ChromaDB directory exists
    chroma_path = Path(args.chroma_path)
    if not chroma_path.exists():
        print(f"ChromaDB directory not found: {chroma_path}")
        return 1
    
    try:
        print("Connecting to ChromaDB...")
        client = chromadb.PersistentClient(path=str(chroma_path))
        
        # List all collections
        collections = client.list_collections()
        print(f"Available collections: {[c.name for c in collections]}")
        
        if not collections:
            print("No collections found in ChromaDB")
            return 0
        
        # Determine which collections to dump
        if args.collection:
            # Dump specific collection
            target_collections = [c for c in collections if c.name == args.collection]
            if not target_collections:
                print(f"Collection '{args.collection}' not found")
                return 1
        else:
            # Dump all collections
            target_collections = collections
        
        # Dump each collection
        for collection_info in target_collections:
            collection = client.get_collection(collection_info.name)
            dump_collection(collection, collection_info.name, args.limit)
        
        # Scene analysis for image collection
        if not args.no_scenes and not args.collection:
            try:
                image_collection = client.get_collection("media_images")
                analyze_scenes(image_collection)
            except Exception as e:
                print(f"Could not analyze scenes: {e}")
        
        print(f"\n{'='*60}")
        print("DUMP COMPLETE")
        print(f"{'='*60}")
        
    except Exception as e:
        print(f"Error connecting to ChromaDB: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())