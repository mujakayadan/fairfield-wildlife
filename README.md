# Fairfield Wildlife Surveillance v2

Automated camera-trap wildlife detection, tracking, and human-in-the-loop verification platform for Fairfield, Iowa (Jefferson County).

## Architecture

- **Backend (`backend/`)**: Python 3.12+, FastAPI, Pydantic v2, SQLite (`aiosqlite`), ONNX Runtime / Ultralytics YOLOv8s (`best.onnx`), and Supervision (`ByteTrack` + `BoxAnnotator`).
- **Frontend (`frontend/`)**: Next.js (App Router, TypeScript, Tailwind CSS) dashboard with live inference lab, human-in-the-loop sighting verification, SSE alert stream, and analytics.
- **ML Benchmarks (`ml/`)**: Held-out test evaluation, dataset leakage/imbalance audit, and PyTorch vs. ONNX CPU latency benchmarks.
- **Paper (`paper/`)**: IEEEtran two-column conference paper.

## Seeded Camera Stations (Fairfield, IA)

1. **Waterworks Park** (`41.0156, -91.9585`)
2. **Jefferson County Park** (`40.9964, -91.9692`)
3. **Chautauqua Park** (`41.0089, -91.9467`)

## Target Species

`bobcat`, `deer`, `opossum`, `raccoon`, `squirrel`

## Quick Start

### Backend

```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Run Backend Checks

```bash
cd backend
uv run pytest
uv run ruff check .
uv run mypy app tests
```

### Docker Compose

```bash
docker compose up --build
```
