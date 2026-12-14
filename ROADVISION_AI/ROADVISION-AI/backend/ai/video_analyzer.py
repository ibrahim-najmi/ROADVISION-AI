import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.ai.pipeline import analyze_video
from backend.ai.settings import AnalysisSettings, CountingLine, SafetySettings


class RoadVideoAnalyzer:
    """Keep the original CLI contract while running the same pipeline as the dashboard."""

    def __init__(self, model_path="yolo11n.pt", confidence=0.35):
        self.model_path = model_path
        self.confidence = confidence

    def analyze_video(self, video_path, output_path, events_path, summary_path,
                      line_ratio, safety_path, zone, expected_direction, proximity_pixels,
                      wrong_way_min_pixels, proximity_min_frames=5):
        source = Path(video_path)
        if not source.is_file():
            raise FileNotFoundError(f"Video not found: {source}")
        settings = AnalysisSettings(confidence=self.confidence, lines=[
            CountingLine(id="default", name="Default road line", start=(0, line_ratio), end=(1, line_ratio))
        ], safety=SafetySettings(zone=zone, expected_direction=expected_direction,
                                 proximity_pixels=proximity_pixels, wrong_way_min_pixels=wrong_way_min_pixels))
        # Retain the legacy CLI’s frame-based option by converting it using the source FPS.
        import cv2

        cap = cv2.VideoCapture(str(source))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 1 <= fps <= 480 else 25
            line_y = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * line_ratio)
        finally:
            cap.release()
        settings.safety.persistence = (proximity_min_frames - 1) / fps
        outputs = list(map(Path, (output_path, events_path, summary_path, safety_path)))
        resolved = {path.resolve() for path in outputs}
        if source.resolve() in resolved:
            raise ValueError("Output paths must differ from the source video.")
        if len(resolved) != len(outputs):
            raise ValueError("Choose a distinct path for each video and CSV output.")
        with TemporaryDirectory(prefix="roadvision-") as work:
            folder = Path(work)
            report, safety, _ = analyze_video(source, folder, "cli", settings, model_path=self.model_path,
                                              legacy_crossings=True)
            for name, path in zip(("annotated.mp4", "traffic_events.csv", "traffic_summary.csv", "safety_alerts.csv"),
                                  outputs):
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / name, path)
            for warning in safety:
                if warning["evidence_path"]:
                    name = warning["evidence_path"]
                    target = outputs[3].with_name(f"{outputs[3].stem}_{name}")
                    shutil.copyfile(folder / name, target)
                    warning["evidence_path"] = target.name
            if any(event["evidence_path"] for event in safety):
                from backend.ai.pipeline import write_csv, SAFETY_FIELDS

                write_csv(outputs[3], SAFETY_FIELDS, safety)
        return report, safety, *(path.resolve() for path in outputs), line_y
