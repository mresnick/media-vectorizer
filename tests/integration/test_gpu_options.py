#!/usr/bin/env python3
"""Test script for GPU options in Media Vectorizer CLI."""

import subprocess
import sys
from pathlib import Path

def run_command(cmd_args):
    """Run a CLI command and return the result."""
    try:
        result = subprocess.run(
            [sys.executable, "main.py"] + cmd_args,
            capture_output=True,
            text=True,
            timeout=30
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "Command timed out"

def test_device_info():
    """Test the device-info command."""
    print("Testing device-info command...")
    returncode, stdout, stderr = run_command(["device-info"])
    
    if returncode == 0:
        print("✓ device-info command works")
        print("Output preview:")
        print(stdout[:300] + "..." if len(stdout) > 300 else stdout)
    else:
        print("✗ device-info command failed")
        print(f"Error: {stderr}")
    
    assert returncode == 0, f"device-info command failed with error: {stderr}"

def test_status_with_device_info():
    """Test the status command with device-info flag."""
    print("\nTesting status --device-info command...")
    returncode, stdout, stderr = run_command(["status", "--device-info"])
    
    if returncode == 0:
        print("✓ status --device-info command works")
        print("Output preview:")
        print(stdout[:300] + "..." if len(stdout) > 300 else stdout)
    else:
        print("✗ status --device-info command failed")
        print(f"Error: {stderr}")
    
    assert returncode == 0, f"status --device-info command failed with error: {stderr}"

def test_help_commands():
    """Test that help shows the new GPU options."""
    print("\nTesting help for new options...")
    
    # Test process command help
    returncode, stdout, stderr = run_command(["process", "--help"])
    
    if returncode == 0 and "--device" in stdout and "--disable-gpu" in stdout:
        print("✓ process command shows new GPU options in help")
    else:
        print("✗ process command help doesn't show GPU options")
        print(f"Error: {stderr}")
    
    assert returncode == 0, f"process --help command failed with error: {stderr}"
    assert "--device" in stdout, "process --help output doesn't contain --device option"
    assert "--disable-gpu" in stdout, "process --help output doesn't contain --disable-gpu option"

def main():
    """Run all tests."""
    print("Testing Media Vectorizer GPU CLI Options")
    print("=" * 50)
    
    tests = [
        test_device_info,
        test_status_with_device_info,
        test_help_commands
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ Test {test.__name__} failed with exception: {e}")
    
    print(f"\nTest Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All tests passed! GPU options are working correctly.")
    else:
        print("⚠️  Some tests failed. Check the output above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)