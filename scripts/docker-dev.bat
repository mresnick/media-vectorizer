@echo off
REM Start Media Vectorizer with docker-compose

echo Starting Media Vectorizer...

REM Build and run the service
docker-compose up --build media-vectorizer

echo.
echo Usage examples:
echo   Interactive mode: docker-compose run --rm media-vectorizer
echo   With arguments:   docker-compose run --rm media-vectorizer --help
echo   Stop service:     docker-compose down