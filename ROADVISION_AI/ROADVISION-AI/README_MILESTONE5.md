# ROADVISION AI — Milestone 5: Live Dashboard

This milestone adds a React dashboard and FastAPI service to the existing YOLO11n + ByteTrack project. It retains the previous CLI workflow and safety analyzer.

## What is included
- React + Vite dashboard with responsive dark professional UI.
- Upload MP4, AVI, MOV, MKV (maximum 500 MB).
- Live annotated MJPEG stream while the backend processes frames.
- Live progress, frame count, vehicle crossings, object density, detected class instances and safety review totals.
- Vehicle-only line-crossing counts. Pedestrians are still detected/tracked and included in road-user density, but are excluded from vehicle crossing totals.
- Vehicle class and density charts.
- Safety heuristic explanation and warnings.
- CSV downloads, annotated MP4 download and SQLite processing history.
- API validation, logging, job status and readable error states.

## Requirements
- Windows 10/11, Python 3.10+ recommended for the dependency stack, Node.js 20+ recommended.
- Existing project virtual environment and YOLO model can be reused. No GPU is required; CPU processing is supported.
- First YOLO model run may download `yolo11n.pt` if it is not already present.

## Install backend (PowerShell)
Open terminal in the project root (the folder containing `backend` and `frontend`):

```powershell
& "C:\Users\Hatim hussain\ROADVISION-AI\venv\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

If your venv is in a different location, activate that existing venv instead. Do not delete or recreate it just for this milestone.

## Start backend
From the project root, with the venv activated:

```powershell
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Keep this terminal open. API health check: http://127.0.0.1:8000/api/health

## Install and start frontend
Open a SECOND terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

## How live processing works
The browser uploads the source video to FastAPI. A background worker decodes and analyzes it frame-by-frame with YOLO tracking. Each annotated frame is JPEG-encoded and exposed as an MJPEG stream; the React page polls job metrics about once per second. When processing completes, the backend finalizes the MP4 and CSV reports. The browser does not need to wait for the entire video before showing the first processed frames.

## Outputs
Generated runtime data is stored in `dashboard_data/`:
- `uploads/` temporary uploads (removed after processing)
- `outputs/` annotated MP4 and three CSV reports
- `roadvision.sqlite3` job history

Do not upload `venv`, `node_modules`, model weights or large output videos to source control. The `.gitignore` covers runtime data.

## Important notes and limitations
- Processing is local to the machine running FastAPI. The UI is a local dashboard, not a public cloud service.
- CPU processing can be slower than real time, depending on video resolution, length and hardware. Live means frames appear as the backend processes them; playback speed is not guaranteed to match original FPS.
- Vehicle crossing line is currently fixed at 70% of frame height for the dashboard workflow. This is a practical default based on earlier test videos; different camera views may need calibration.
- Density is a simple object-count heuristic: Low 0–5, Medium 6–15, High 16+ detected road users per frame. It is not an official traffic engineering level.
- `detected_class_instances` counts per-frame detections, not unique physical vehicles. `total_line_crossings` counts unique tracked vehicle IDs that crossed the line once during a job.
- Safety outputs are experimental image-space review prompts. Pixel distances are not metres; they are not collision predictions, certified alerts or proof of violations. Camera perspective, occlusion and tracking errors can cause missed or false signals.
- SQLite history is local to this installation. It stores job metadata and summary; output files remain in `dashboard_data/outputs`.
- This is a local development milestone. Before public deployment, add authentication, access controls, upload quotas, retention/cleanup policies, HTTPS, and stronger isolation.

## Existing CLI workflow
The original command remains available:

```powershell
python -m backend.scripts.analyze_video "$env:USERPROFILE\OneDrive\Desktop\video.mp4" --line-ratio 0.70
```

## Tests
```powershell
python -m unittest discover -s tests -v
```
