# Agent Development Guidelines

## Project Overview

A basketball highlight detection and video editing system for half-court basketball games.

## Development Commands

- Use Python 3.12, uv, and FFmpeg.
- Install dependencies: `uv sync --locked --extra detection`
- Run tests: `uv run python -m unittest discover -s tests -v`

## Coding Standards

- Follow PEP 8 and use descriptive names.
- Use snake_case for functions and variables, and PascalCase for classes.
- Add type hints to new public functions and prefer pathlib for filesystem operations.
- Write concise, readable, and maintainable code. Prioritize readability over fewer lines of code.
- Follow KISS, DRY, and YAGNI. Reuse existing utilities and avoid unnecessary complexity.
- Apply SOLID principles where appropriate, favoring single responsibility and composition over inheritance.
- Follow the existing architecture and avoid unrelated refactoring.
- Reuse existing files, directories, and entry points, including for training experiments and debugging.
- Do not create extra files or directories, including generated artifacts, unless the user explicitly requests them or approves them in advance. If a new file or directory is necessary, explain why and give its proposed path before asking for approval.

## Testing

- Add unit tests for new features and regression tests for bug fixes.
- Mock expensive model inference and avoid GPU dependencies in unit tests.
- Run relevant tests before completing changes.
- Report test failures and any tests that could not be executed.

## Security and Git Workflow

- Never commit secrets, webhook URLs, raw videos, or generated artifacts.
- Never overwrite original video files.
- Keep changes small and focused.
- Do not push changes or modify model weights without explicit approval.

## Project-specific Constraints

- Keep training, inference, detection, and video processing logic separate.
- Preserve existing CLI behavior unless explicitly requested.
- Preserve source frame rates and audio/video synchronization. Do not assume exactly 60 FPS.
- Follow Cookiecutter Data Science conventions. Keep original inputs in `data/raw/`, caches in `data/interim/`, training data in `data/processed/`, weights and checkpoints in `models/`, and generated reviews and results in `reports/`.
- Keep YOLO and classifier weights separate.
- Preserve training and evaluation reproducibility.
- Document changes to CLI usage, configuration, and inference parameters.
