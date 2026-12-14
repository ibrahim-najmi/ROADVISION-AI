# RoadVision AI

RoadVision AI is a local dashboard for recorded traffic videos. It counts vehicles and pedestrians, estimates how busy the road is, and shows video with detection boxes and counting lines. It also highlights footage where a person and vehicle stayed close together.

## Run on Windows

Open PowerShell and start the backend. The repository already has a virtual environment in the outer workspace folder. These commands use port 8001 so an older server on port 8000 can remain separate.

```powershell
Set-Location 'C:\Users\Hatim hussain\ROADVISION-AI\ROADVISION_AI\ROADVISION-AI'
$python = (Resolve-Path '..\..\venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt
& $python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8001
```

If the virtual environment is missing, use `py -3.12 -m venv .venv` from the application folder and set `$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path` before installing the requirements. The FFmpeg wheel included in the requirements produces browser-playable MP4s. No separate FFmpeg installation is required.

Keep the backend terminal open. Open a second PowerShell window with Node.js 22.12 or newer.

```powershell
Set-Location 'C:\Users\Hatim hussain\ROADVISION-AI\ROADVISION_AI\ROADVISION-AI\frontend'
npm.cmd ci
$env:VITE_API_URL = 'http://127.0.0.1:8001/api'
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [the dashboard](http://127.0.0.1:5173). Select an MP4, AVI, MOV or MKV file under 500 MB and select **Start analysis**. The video panel shows progress and plays the analyzed video when ready. Previously analyzed clips are available under **History**.

## Understand the results

| Result | Meaning |
| --- | --- |
| Total vehicles detected | Confirmed vehicle tracks seen during the clip. The five counts in Vehicle breakdown add up to this total. |
| Pedestrians detected | Confirmed pedestrian tracks seen during the clip. |
| Traffic level | Low for up to 5, Medium for more than 5 through 15, and High for more than 15 vehicles visible on average. Blank frames are excluded from the average. |
| Vehicles passing counting line | Confirmed vehicles that crossed at least one counting line. A vehicle that crosses several lines contributes once to this total. |
| Safety alerts | Potential proximity concerns to review in the video. Ordinary movement into the monitoring area does not create a warning. |

The **Fast** model uses YOLO11n. **Balanced** uses YOLO11s and takes more processing time on CPU. Both use official weights pretrained on the [COCO dataset](https://docs.ultralytics.com/datasets/detect/coco/). Missing weights download when the model is selected for a job. The default tracker follows detections across frames with ByteTrack. A track contributes to the totals once it has been observed in at least three frames. Its class uses confidence-weighted observations across the clip. A finite counting line is tested against the bottom of each tracked box.

Most videos work with the defaults. Open **Settings** to change the model, move the main counting line, draw an additional line on the preview, or hide tracking numbers. You can name lines and their two crossing directions. The traffic level and totals use the video you submit. **Technical Details** shows the model, tracker, device, frame counts and processing times.

## Downloads

- **Traffic Summary CSV** gives one row per video with the total counts, breakdown, crossing count, traffic level, and number of safety warnings.
- **Vehicle Details CSV** gives one row per confirmed vehicle, with the first and last appearance, average winning-class confidence, and crossing details. If a vehicle passes multiple lines, the line names, directions, and times are listed in matching order within that row.
- **Safety Alerts CSV** lists warnings, timestamps, involved tracking numbers, and evidence image names.
- **Analyzed MP4** contains the detection boxes, labels, and counting lines.

New jobs generate only these three CSVs and one MP4, with preview and evidence images when available. Earlier jobs and their downloads remain in local history. Older jobs may have fewer dashboard results or a video format that needs an external media player.

## Limits

Counts estimate visible road users. Occlusion may split one vehicle into several tracks, and brief appearances can be missed. A crossing only counts for the segment you configured. The density levels are count-based and depend on the camera view. A proximity alert is a prompt for manual review. The output video does not carry the source audio. Signal review, wrong-way detection, road-region analysis, and calibrated speed are deferred from the dashboard and disabled by default. Their tested backend implementations remain available for developer experiments in `backend/ai/settings.py`, alongside the optional BoT-SORT tracker. No dataset training is required to use the dashboard.

## Test

From any new PowerShell window:

```powershell
Set-Location 'C:\Users\Hatim hussain\ROADVISION-AI\ROADVISION_AI\ROADVISION-AI'
& '..\..\venv\Scripts\python.exe' -m unittest discover -s tests -v
$env:VITE_API_URL = 'http://127.0.0.1:8001/api'
npm.cmd --prefix frontend run build
Invoke-RestMethod 'http://127.0.0.1:8001/api/health'
```

The [API documentation](http://127.0.0.1:8001/docs) lists the endpoints. The [upgrade report](UPGRADE_REPORT.md) and [audit](AUDIT_REPORT.md) document the earlier versions and benchmark context. [Future training notes](TRAINING.md) are optional.
