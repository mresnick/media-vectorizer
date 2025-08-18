# Simplified Dockerfile for Media Vectorizer CLI Tool
FROM python:3.12-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create app user and directory with home directory
RUN groupadd -r appuser && useradd -r -g appuser -d /home/appuser -m appuser
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY config/ ./config/
COPY main.py ./
COPY pyproject.toml ./

# Create scripts directory first, then copy if it exists
RUN mkdir -p ./scripts/
COPY scripts/ ./scripts/

# Create necessary directories
RUN mkdir -p /app/media /app/frames /app/chroma /app/logs /app/.cache /app/.processing_markers && \
    mkdir -p /home/appuser/.cache/media-vectorizer

# Set ownership
RUN chown -R appuser:appuser /app && \
    chown -R appuser:appuser /home/appuser
USER appuser

# Default command - run without --help for interactive use
CMD ["python", "main.py"]
