# RoadVision AI final audit

The audit reviewed the upgraded detector and tracker integration, geometry, traffic analytics, safety and camera modules, video and image CLIs, FastAPI, SQLite and CSVs, React dashboard and styles, dependency declarations, tests, and documentation. The prior development report describes the initial upgrade. This report records the subsequent fixes and full original-video rerun.

## Findings and fixes

| Area | Finding and correction |
| --- | --- |
| Unique vehicles | Competing vehicle subtypes divided their votes against the person class. The registry now weighs vehicle evidence as a group and then chooses the vehicle subtype. Each confirmed track contributes to one group and at most one vehicle class. The original-video report contains 71 distinct vehicle IDs and 71 class assignments. |
| Tracker isolation | The same detector cache serves both jobs, with independent tracker state and job-local IDs. Tests exercise actual ByteTrack and BoT-SORT association on synthetic detections, including a missed frame. Concurrent real-inference jobs also produced matching totals for the same short fixture. |
| Line geometry | Connecting only the points outside the dead band could draw a shortcut across a line a vehicle went around. Counting now intersects adjacent track observations and requires confirmation outside the band on the opposite side. The CSV distinguishes the interpolated contact coordinates and time from the confirmation box center and frame. |
| Timing and density | Decoder timestamps can start at a nonzero offset. The source clock now rebases to the start of the clip and accounts for missing or repeated timestamps. Frame-based density excludes invalid frames. Time percentages account for valid frame exposure intervals, with the last exposure estimated from source FPS. The final preview shows the last valid frame and uses finalized crossing counts. |
| Safety review | Proximity hysteresis now applies after an alert so a pair must remain within the configured distance before triggering its first warning in the episode. Wrong-way review compares positions across a consistent time interval. Red-light warnings tied to tracks ultimately classified as pedestrians are excluded from final reports. |
| Camera calculations | Road occupancy uses consistent polygon and box coordinates when rasterizing at reduced resolution. Speed samples restart when a vehicle leaves the calibrated region, when the tracking gap is too long, or when a displacement implies implausible speed. Validation rejects touching or overlapping nonadjacent road-polygon edges. |
| API and storage | Live and persisted job settings now have the same JSON schema. Cancelling queued work immediately releases its upload. Shutdown cancels or waits for queued and running workers, and terminal persistence failures are logged. History reads are synchronized with job updates. The archived SQLite schema and report locations remain supported. |
| Frontend | Stale history, polling and cancellation responses can no longer overwrite a newer selection or regress a terminal job. The production bundle uses backend metric field names and can fetch from the upgraded API at the local preview origin. |
| Local files and exports | The CLIs reject an output path that overwrites the input or aliases another output. The training script rejects dataset YAML download instructions. CSVs escape spreadsheet formula prefixes in user-entered line names. New local virtual environments are ignored by Git. |

## Full original video

The archived job recorded `video1.mp4`. A matching source file was found in OneDrive Desktop. OpenCV decoded its final frame with a maximum pixel value of zero. The audit used the default YOLO11n detector at 640, ByteTrack, CPU, and the default 70%-height counting line. The source was 1280 × 720, 251 frames at 30 FPS, with duration 8.3667 seconds. The audit used isolated job storage and left the archived history intact.

| Metric | Original reported or archived | Audited rerun |
| --- | ---: | ---: |
| Frames processed | 251 | 251 |
| Valid / invalid frames | — | 250 / 1 |
| Cumulative vehicle detections | 2,490 | 3,435 |
| Unique vehicle tracks | — | 71 |
| Car, truck, bus, motorcycle, bicycle tracks | — | 56, 13, 0, 2, 0 |
| Vehicle observations per frame | 9.92 across 251 processed frames | 13.74 across 250 valid frames |
| Peak vehicles in one frame | — | 18 |
| Average / peak road-user observations per frame | 10.12 / 15 | 14.22 / 21 |
| Default-line crossings | 4 upward | 3 upward, each on a different car track |
| Informational safety events | 26 | 34 |
| Safety warnings | 1 proximity | 1 proximity |
| Density display | Low on the final frame | Medium overall; High on frame 250 |
| Processing | — | 70.813 seconds at 3.54 processing FPS on CPU |

The last valid frame contained 17 vehicle observations. Vehicle-based density was Medium for 84% and High for 16% of valid video time. The rerun had 121 cumulative pedestrian observations and 17 unique pedestrian tracks. Its cumulative vehicle detections comprised 2,976 car, 372 truck, 14 bus and 73 motorcycle observations. No confirmed vehicle track finished with bus as its winning class. The original counters came from the earlier tracking output. The audited counters also retain qualifying detections without an assigned ID and observations used for tracker recovery. Crossing geometry changed from box centers to bottom-center contacts with hysteresis. These differences are observed changes in measurement behavior. An independent vehicle and crossing annotation would be necessary to determine which counts are closer to physical ground truth.

## Validation and limits

- 25 backend tests passed, including cases for short-line geometry, tracker isolation, density, safety persistence, camera calculations, queued cancellation, CSV exports and a legacy SQLite migration.
- The frontend production build passed. The preview served the production HTML and entry bundle over localhost. Dashboard field mapping was checked against the API and CSV results. Interactive browser verification remains incomplete because Chrome accessibility timed out during the audit.
- The full original-video run and a separate two-tracker CPU smoke test exercised the API. All ten report types, the final preview and the safety list returned successfully with the local preview CORS origin. A corrupt MP4 failed with a clear error and its upload was cleaned up.
- Tracker IDs can still switch or fragment under occlusion. One track contributes at most one crossing to a given line, so repeated passes on the same line by the same ID are outside the current counting rule. The single default line does not cover every intersection movement.
- Red-light and calibrated speed measurements require camera-specific setup. No signal regions, lane exceptions or survey points were supplied for this rerun. The experimental safety rules do not establish violations or collision risk. CUDA and YOLO11s/YOLO11m were outside this audit run.

## Reproduce on Windows

Run the following from the application folder in a PowerShell terminal. These commands use the existing workspace virtual environment. Port 8001 avoids the older API instance observed on port 8000 during testing.

```powershell
Set-Location 'C:\Users\Hatim hussain\ROADVISION-AI\ROADVISION_AI\ROADVISION-AI'
& ..\..\venv\Scripts\python.exe -m pip install -r requirements.txt
& ..\..\venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8001
```

Open a second terminal in the same folder.

```powershell
npm.cmd --prefix frontend ci
$env:VITE_API_URL = 'http://127.0.0.1:8001/api'
npm.cmd --prefix frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

In a third terminal, run the automated checks and test the live API with the source clip.

```powershell
& ..\..\venv\Scripts\python.exe -W error::ResourceWarning -m unittest discover -s tests -v
$env:VITE_API_URL = 'http://127.0.0.1:8001/api'
npm.cmd --prefix frontend run build
Invoke-RestMethod 'http://127.0.0.1:8001/api/health'
$clip = Join-Path $env:USERPROFILE 'OneDrive\Desktop\video1.mp4'
$job = curl.exe -fsS -F "video=@$clip" 'http://127.0.0.1:8001/api/jobs' | ConvertFrom-Json
if (-not $job.id) { throw 'Video upload failed.' }
do {
    Start-Sleep -Seconds 2
    $job = Invoke-RestMethod "http://127.0.0.1:8001/api/jobs/$($job.id)"
} while ($job.status -in @('queued','processing','cancelling'))
$job | ConvertTo-Json -Depth 8
```

Open the [local dashboard](http://127.0.0.1:5173), choose **View** on the completed job in history, and compare the traffic, safety, and frame figures with the API and CSVs. To test the preview editor, upload the source in the browser, expand **Analysis configuration**, draw and name a line, and run a separate job.
