# Repository Guidelines

## Project Structure & Module Organization
- `main.py`: entry point for real-time gesture recognition with MediaPipe; adapt camera capture and OSC client wiring here.
- `gesture_recognizer.task`: TensorFlow Lite gesture model; keep the path configurable if you move the repo.
- `pyproject.toml` / `uv.lock`: Python 3.12 metadata and pinned dependencies (MediaPipe, OpenCV, python-osc); update both when adding packages.
- `.venv/`: local virtual environment (not committed); recreate rather than editing in place.

## Build, Test, and Development Commands
- Create env: `python -m venv .venv && source .venv/bin/activate` (or `uv sync` to install from the lockfile).
- Run the app: `python main.py` (or `uv run python main.py`) with a webcam attached; ensure the model path matches your workspace.
- Dependency updates: `uv add <package>` followed by `uv lock` to refresh `uv.lock`.
- Format check (recommendation if added): `python -m ruff format .` or `python -m black .` once a formatter is configured.

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indentation; use type hints on public functions and callbacks.
- Prefer explicit names for streams and ports (e.g., `osc_client`, `camera_index`); avoid hard-coded absolute paths—use config variables instead.
- Keep functions small; isolate camera capture, gesture recognition, and OSC emission into dedicated helpers for easier testing.

## Testing Guidelines
- No automated tests exist yet; add `pytest`-style tests under `tests/` named `test_*.py`.
- Mock camera frames and OSC clients to keep tests deterministic; avoid requiring hardware in CI.
- Target core behaviors: frame preprocessing, callback invocation, and message formatting. Run with `pytest -q` once added.

## Commit & Pull Request Guidelines
- Use clear, imperative commit subjects (e.g., `Add OSC client wiring`) and keep bodies concise about why the change matters.
- For PRs, include: goal, key changes, how to run/demo, and any risks (camera/OS-specific). Add screenshots or short logs when modifying runtime behavior.
- Note any dependency or model file changes explicitly so reviewers can verify compatibility.
