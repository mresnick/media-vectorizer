@echo off
REM Run tests using docker-compose

echo Running tests in Media Vectorizer container...
docker-compose run --rm media-vectorizer python -m pytest tests/ -v --cov=src --cov-report=html --cov-report=term

echo Tests completed!
echo To view coverage report: open htmlcov/index.html