<h1 align="center">fairfield-wildlife</h1>

<p align="center">
  <em>Event-triggered edge wildlife detection · ByteTrack deduplication · Human-in-the-loop verification</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python >= 3.12" />
  <img src="https://img.shields.io/badge/Next.js-16-181717?style=for-the-badge&logo=nextdotjs&logoColor=white" alt="Next.js 16" />
  <img src="https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <a href="https://github.com/mujakayadan/fairfield-wildlife/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/mujakayadan/fairfield-wildlife/ci.yml?branch=dev&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI" />
  </a>
</p>

---

Camera traps and roadside sensors produce thousands of empty frames and duplicate detections per sighting. **fairfield-wildlife** turns raw frames and video streams into deduplicated, human-verified wildlife events for five Iowa species (`bobcat`, `deer`, `opossum`, `raccoon`, and `squirrel`) across monitoring stations in Fairfield, Iowa (Jefferson County).

## Architecture

```mermaid
flowchart LR
  Input["Camera Frames & Video"] --> Detector["YOLOv8s (ONNX Runtime)"]
  Detector --> Tracker["Supervision ByteTrack"]
  Tracker --> API["FastAPI + SQLite (aiosqlite)"]
  API -->|SSE Alert Stream| UI["Next.js Verification Dashboard"]
  UI -->|Approve / Reject| API
```

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Backend &amp; Inference</h3>
      <p>FastAPI service running ONNX Runtime / Ultralytics YOLOv8s (<code>best.onnx</code>), Supervision ByteTrack multi-object deduplication, and SQLite persistence with SSE alerts.</p>
      <p><a href="backend/"><code>backend/</code></a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Verification Dashboard</h3>
      <p>Next.js 16 App Router UI with React 19, TypeScript, and Tailwind CSS v4 for live inference testing, sighting verification, and station analytics.</p>
      <p><a href="frontend/"><code>frontend/</code></a></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>ML Evaluation &amp; Audits</h3>
      <p>Dataset split audits, leakage checks, held-out test metrics, and PyTorch vs. ONNX Runtime CPU latency benchmarks.</p>
      <p><a href="ml/"><code>ml/</code></a></p>
    </td>
    <td width="50%" valign="top">
      <h3>Research Manuscript</h3>
      <p>Single-column LaTeX paper covering dataset diagnostics, <code>close_mosaic</code> training dynamics, architecture, and held-out benchmarks.</p>
      <p><a href="paper/main.tex"><code>paper/</code></a></p>
    </td>
  </tr>
</table>

## Seeded Stations &amp; Target Species

- **Target species.** `bobcat`, `deer`, `opossum`, `raccoon`, `squirrel`.

| Station | Latitude | Longitude |
| --- | --- | --- |
| Waterworks Park | `41.0156` | `-91.9585` |
| Jefferson County Park | `40.9964` | `-91.9692` |
| Chautauqua Park | `41.0089` | `-91.9467` |

## Quick Start

### Docker Compose

```bash
docker compose up --build
```

### Backend (`uv`)

```bash
cd backend
uv sync --locked
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend (`pnpm`)

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

### ML Benchmarks (`uv`)

```bash
cd ml
uv sync --locked
uv run python analyze_dataset.py
uv run python evaluate.py
uv run python generate_figures.py
```

## Verification

Run the same checks configured in [the CI workflow](.github/workflows/ci.yml):

```bash
# Backend
cd backend
uv run ruff check .
uv run mypy app tests
uv run pytest -v

# Frontend
cd ../frontend
pnpm lint
pnpm exec tsc --noEmit
pnpm build
```

## Repository Layout

```text
fairfield-wildlife/
├── .github/workflows/   # CI (backend + frontend) and GitOps PR policy
├── backend/             # FastAPI + ONNX Runtime + ByteTrack + SQLite
├── frontend/            # Next.js 16 + React 19 + Tailwind CSS v4 dashboard
├── ml/                  # Dataset audit, held-out evaluation, and figures
├── paper/               # LaTeX manuscript (main.tex, sections/, figures/)
└── docker-compose.yml   # Local multi-service stack
```
