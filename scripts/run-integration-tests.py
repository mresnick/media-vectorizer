#!/usr/bin/env python3
"""
Script to run integration tests for the Media Vectorizer project.

This script helps run integration tests with proper setup and environment checks.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))


def check_dependencies():
    """Check if required dependencies are available."""
    missing_deps = []
    
    try:
        import cv2
        print(f"✓ OpenCV version: {cv2.__version__}")
    except ImportError:
        missing_deps.append("opencv-python")
        print("✗ OpenCV not found")
    
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
    except ImportError:
        missing_deps.append("torch")
        print("✗ PyTorch not found")
    
    try:
        import transformers
        print(f"✓ Transformers version: {transformers.__version__}")
    except ImportError:
        missing_deps.append("transformers")
        print("✗ Transformers not found")
    
    try:
        import chromadb
        print(f"✓ ChromaDB version: {chromadb.__version__}")
    except ImportError:
        missing_deps.append("chromadb")
        print("✗ ChromaDB not found")
    
    try:
        import clip
        print("✓ CLIP model available")
    except ImportError:
        missing_deps.append("clip-by-openai")
        print("✗ CLIP not found")
    
    if missing_deps:
        print(f"\nMissing dependencies: {', '.join(missing_deps)}")
        print("Install them with: pip install " + " ".join(missing_deps))
        return False
    
    return True


def run_tests(test_path=None, verbose=False, markers=None):
    """Run the integration tests."""
    cmd = ["python", "-m", "pytest"]
    
    # Add test path
    if test_path:
        cmd.append(test_path)
    else:
        cmd.append("tests/integration/")
    
    # Add markers
    if markers:
        cmd.extend(["-m", markers])
    else:
        cmd.extend(["-m", "integration"])
    
    # Add verbosity
    if verbose:
        cmd.append("-v")
    
    # Add other useful options
    cmd.extend([
        "--tb=short",
        "--color=yes",
        "--disable-warnings",
        "-s"  # Don't capture output so we can see print statements
    ])
    
    print(f"Running command: {' '.join(cmd)}")
    print("-" * 50)
    
    # Change to project root directory
    os.chdir(project_root)
    
    # Run tests
    result = subprocess.run(cmd)
    return result.returncode


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run Media Vectorizer integration tests")
    parser.add_argument(
        "--test-path", 
        help="Specific test file or directory to run"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true",
        help="Run with verbose output"
    )
    parser.add_argument(
        "--markers",
        help="Pytest markers to filter tests (e.g., 'integration and not slow')"
    )
    parser.add_argument(
        "--skip-deps-check",
        action="store_true",
        help="Skip dependency checking"
    )
    
    args = parser.parse_args()
    
    print("Media Vectorizer Integration Test Runner")
    print("=" * 50)
    
    # Check dependencies unless skipped
    if not args.skip_deps_check:
        print("Checking dependencies...")
        if not check_dependencies():
            print("\nDependency check failed. Use --skip-deps-check to run anyway.")
            return 1
        print("\nAll dependencies found!")
    
    print("\nRunning integration tests...")
    return_code = run_tests(
        test_path=args.test_path,
        verbose=args.verbose,
        markers=args.markers
    )
    
    if return_code == 0:
        print("\n✓ All tests passed!")
    else:
        print(f"\n✗ Tests failed with return code: {return_code}")
    
    return return_code


if __name__ == "__main__":
    sys.exit(main())