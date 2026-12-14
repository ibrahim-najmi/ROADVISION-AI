# RoadVision AI upgrade report

## Findings from the original application

| Reported behavior | Verified cause |
| --- | --- |
| 2,490 vehicle detections in an 8.37-second clip | The API incremented each raw class counter for every result frame. React read that cumulative map for the class chart. The supplied breakdown was 2,143 car, 306 truck, 11 bus and 30 motorcycle observations, or about 9.92 observations per processed frame. |
| Four line crossings | The dashboard counted a vehicle ID once when its box center crossed one horizontal line at 70% of frame height. Vehicle movements elsewhere in the intersection do not pass that rule. |
| Zero current objects and Low current density | The worker processed every decoded frame, then kept the last frame's object count and density as the completed job's live metrics. A black ending can explain the displayed values. The original source clip was absent, so its contents and final-frame pixels could not be verified directly. |
| 27 safety review events | The archived 251-frame job contains 26 `ZONE_ENTRY_INFO` records and one `PERSISTENT_PROXIMITY_REVIEW` warning. The dashboard counted both severities together. The archived CSV shows no direction warnings. Reviewing the original clip would be necessary to determine whether the proximity prompt described a meaningful interaction. |

The persisted traffic summary for that archive contains 251 processed frames, 10.12 average road-user observations per frame, a peak of 15 road users, four upward crossings and 99.6% Medium density under the original road-user heuristic. Historical artifacts contain no comparable unique-vehicle count, valid-frame count, or processing duration for that run.

## Changes

- **Counting and classification** Each job owns a persistent track registry with confidence-weighted voting, frame and time bounds, class evidence and bounded trajectory history. Counts for the five vehicle classes sum to the distinct vehicle track count. Trackless detections, raw cumulative observations, visible vehicles, distinct crossing vehicles and per-line events have separate fields.
- **Camera geometry** The preview editor supports normalized horizontal, vertical and diagonal segments, draggable endpoints, names and deletion. Bottom-center trajectories, segment intersection, hysteresis, a time gap limit and per-track/per-line deduplication drive directed counts. A road polygon can summarize image-area coverage.
- **Density and completion** Aggregates exclude flat or blank frames and include valid empty frames. Frames processed, valid and invalid counts, vehicle and total road-user averages, peak counts, and valid-time density percentages accompany the final valid preview.
- **Models and tracking** The dashboard offers YOLO11n, YOLO11s, YOLO11m, ByteTrack and BoT-SORT. Confidence, IoU, size, classes, tracker buffer, matching and low-confidence recovery are configurable. A process-level detector cache serializes inference and job-local trackers retain independent state. CPU inference limits PyTorch to at most four intra-op threads. The BoT-SORT option uses motion compensation with ReID disabled.
- **Safety and measurement** The zone, direction, proximity, persistence and cooldown are configurable. Warnings use elapsed source time and one alert per continuous episode, with timestamped images for warning frames. Optional red-light review uses cropped HSV signal state and lane-specific stop lines. Homography-based approximate speed requires a measured road-plane quadrilateral and sufficient recent motion samples.
- **Backend and dashboard** FastAPI bounds job concurrency, handles invalid uploads and missing FPS, supports cancellation, and publishes completed artifacts from per-job staging directories. The frontend uses the API's live and completed values for overview, class and density charts, processing information, and paginated safety details.
- **Storage** A nullable `result_json` column is added to the existing SQLite `jobs` table at application startup. Legacy columns and report lookup remain supported. New jobs save configuration, frame totals and final metrics. The decoder and writer are closed on every outcome. SQLite connections close explicitly on Windows. Uploads and unpublished job files are removed at job end.
- **Dependencies** Requirements now declare Pydantic 2 for API and settings validation and bound Ultralytics to the 8.x series from 8.3 onward. The existing FastAPI, OpenCV, LAP, React, Vite, and Recharts stack is retained.

## File inventory

| Status | Paths |
| --- | --- |
| Modified backend | `backend/ai/traffic_analytics.py`, `backend/ai/safety_analyzer.py`, `backend/ai/video_analyzer.py`, `backend/api/main.py`, `backend/scripts/detect_image.py`, `requirements.txt` |
| New backend | `backend/ai/settings.py`, `backend/ai/geometry.py`, `backend/ai/tracking.py`, `backend/ai/camera.py`, `backend/ai/pipeline.py`, `backend/scripts/train_detector.py` |
| Modified frontend | `frontend/src/App.jsx`, `frontend/src/styles.css` |
| New frontend | `frontend/src/Configuration.jsx`, `frontend/src/Chart.jsx` |
| Tests and documentation | `tests/test_upgrade.py`, updated `README.md` and `README_MILESTONE5.md`, new `TRAINING.md` and this report |

## Verification and observed results

The unit and integration suite covers deduplication, confidence voting, tracker isolation and recovery, line geometry and jitter, density and blank frames, ROI box union, time-based review rules, signal ambiguity, calibration and speed, CSVs, job state, cancellation, and SQLite migration. The production Vite build compiles the dashboard. A separate FastAPI HTTP smoke test used actual local YOLO11n weights and successfully fetched the final preview, safety-list response, classification CSV and annotated MP4 for both trackers.

The CPU smoke fixture used the first 12 frames of a previously annotated export resized to 640 × 360 and one appended black frame. It checks that real detections flow through tracking, reporting and preview generation. The embedded annotations, short duration, cold first run and shared model cache limit the interpretation of these numbers.

| Observed metric | YOLO11n + ByteTrack | YOLO11n + BoT-SORT |
| --- | ---: | ---: |
| Frames processed | 13 | 13 |
| Valid / invalid frames | 12 / 1 | 12 / 1 |
| Cumulative vehicle detections | 41 | 41 |
| Unique vehicle tracks | 5 | 5 |
| Unique classes | 2 car, 3 bus | 2 car, 3 bus |
| Line crossing events | 0 | 0 |
| Average vehicles per valid frame | 3.42 | 3.42 |
| Peak vehicles per valid frame | 6 | 6 |
| Safety events | 0 | 0 |
| Processing FPS | 0.35 | 1.09 |
| Processing duration | 36.707 s | 11.876 s |

A matched before-and-after evaluation and YOLO11n versus YOLO11s comparison on the original clip require its unannotated source. Ground-truth labels are required for accuracy claims. CUDA and the larger weight downloads were outside the verified CPU smoke configuration. Distinct tracker IDs can still split a vehicle after long occlusions or switch IDs during close interactions. Signal crops and calibrated speeds require per-camera verification on source footage.

## Run and test

From the directory containing `backend` and `frontend`, with the workspace Python environment active, run the backend and frontend in separate PowerShell terminals.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

```powershell
python -m unittest discover -s tests -v
npm.cmd --prefix frontend run build
```

The [README](README.md) includes a manual dashboard test, configuration instructions, report descriptions and a ground-truth evaluation procedure. The [training guide](TRAINING.md) describes grouped splits, YOLO labels and optional fine-tuning for locally annotated categories.
