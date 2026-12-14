import csv
import logging
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from imageio_ffmpeg import write_frames

from backend.ai.camera import Calibration, RoadRegion, SignalReview
from backend.ai.safety_analyzer import SafetyAnalyzer
from backend.ai.tracking import Inference
from backend.ai.traffic_analytics import VEHICLES, TrafficAnalytics, observations, valid_frame

log = logging.getLogger("roadvision")
PUBLIC_REPORTS = {"traffic_summary", "vehicle_details", "safety_alerts", "video"}
LEGACY_REPORTS = {"traffic_events", "safety_events", "unique_vehicles", "classification",
                  "direction_summary", "frame_analytics", "density_summary", "performance"}
CROSSING_FIELDS = ("job_id", "frame", "timestamp", "track_id", "class", "confidence", "line_id",
                   "line_name", "direction", "center_x", "center_y", "crossing_x", "crossing_y")
SAFETY_FIELDS = ("title", "event_type", "timestamp", "track_id_or_pair", "severity", "details",
                 "evidence_path", "frame")
WARNING_TITLES = {
    "PERSISTENT_PROXIMITY_REVIEW": "Road users too close",
    "DIRECTION_REVIEW": "Possible unusual direction",
    "POTENTIAL_RED_LIGHT_REVIEW": "Possible red-light crossing",
}


class Cancelled(Exception):
    pass


class SourceClock:
    def __init__(self, fps):
        self.interval = 1 / fps
        self.origin = None
        self.time = -self.interval

    def advance(self, position_msec):
        default = self.time + self.interval
        source = position_msec / 1000
        if not isfinite(source) or source < 0:
            self.time = default
            return self.time
        if self.origin is None:
            self.origin = source - default
        position = source - self.origin
        self.time = position if position > self.time + 1e-9 else default
        return self.time


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def csv_text(value):
    # Keep names and filenames as text when the CSV is opened in a spreadsheet.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def annotate(frame, rows, traffic, config):
    height, width = frame.shape[:2]
    image = frame.copy()
    for tid, label, _, box in rows:
        track = traffic.tracks.get(tid)
        tag = track.label if track and track.confirmed else label
        if track and track.confirmed and config.show_tracking_ids:
            tag = f"#{tid} {tag}"
        if track and track.confirmed and track.speed is not None:
            tag += f" ~{track.speed:.0f} km/h"
        x1, y1, x2, y2 = map(int, box)
        color = (255, 170, 65) if label == "person" else (110, 220, 110)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, tag, (max(x1, 0), max(y1 - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
        if track and track.confirmed and config.trajectories and len(track.trajectory) > 1:
            points = np.array([(x, y) for _, x, y in track.trajectory], dtype=np.int32)
            cv2.polylines(image, [points], False, color, 1, cv2.LINE_AA)

    def pixel(point):
        return round(point[0] * (width - 1)), round(point[1] * (height - 1))

    for line in config.lines:
        start, end = pixel(line.start), pixel(line.end)
        cv2.line(image, start, end, (0, 232, 255), 2)
        cv2.putText(image, line.name, (max(4, min(start[0], end[0])), max(16, (start[1] + end[1]) // 2 - 9)),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 232, 255), 1, cv2.LINE_AA)
    if config.show_monitoring_zone and config.safety.enabled:
        left, top, right, bottom = config.safety.zone
        cv2.rectangle(image, pixel((left, top)), pixel((right, bottom)), (0, 165, 255), 1)
    return image


def export_reports(path, config, traffic, warnings, summary, filename, legacy_job_id=None):
    class_counts = summary["unique_vehicle_classes"]
    totals = {
        "video_filename": csv_text(filename),
        "video_duration_seconds": summary["video_duration"],
        "total_vehicles_detected": summary["unique_vehicles"],
        "cars": class_counts["car"], "trucks": class_counts["truck"], "motorcycles": class_counts["motorcycle"],
        "buses": class_counts["bus"], "bicycles": class_counts["bicycle"],
        "pedestrians_detected": summary["unique_pedestrians"],
        "vehicles_crossing_counting_lines": summary["unique_crossing_vehicles"],
        "average_visible_vehicles": summary["average_vehicles_per_frame"],
        "maximum_visible_vehicles": summary["maximum_vehicles_per_frame"],
        "overall_traffic_level": summary["overall_density"],
        "total_safety_warnings": summary["safety_warnings"],
    }
    write_csv(path / "traffic_summary.csv", totals.keys(), [totals])

    lines = {line.id: line for line in config.lines}
    by_track = defaultdict(list)
    for event in sorted(traffic.events, key=lambda event: event["timestamp"]):
        by_track[event["track_id"]].append(event)

    def vehicle_rows():
        for track in traffic.tracks.values():
            if not track.confirmed or track.label not in VEHICLES:
                continue
            crossings = by_track[track.id]
            yield {
                "tracking_id": track.id, "vehicle_type": track.label,
                "first_appearance_seconds": round(track.first_time, 4),
                "last_appearance_seconds": round(track.last_time, 4),
                "mean_winning_class_confidence": round(track.confidence, 3),
                "crossed_counting_line": "yes" if crossings else "no",
                "counting_line_names": "\n".join(csv_text(lines[event["line_id"]].name) for event in crossings),
                "crossing_directions": "\n".join(
                    csv_text(getattr(lines[event["line_id"]], event["direction"] + "_name")) for event in crossings),
                "crossing_timestamps_seconds": "\n".join(f'{event["timestamp"]:.4f}' for event in crossings),
            }

    fields = ("tracking_id", "vehicle_type", "first_appearance_seconds", "last_appearance_seconds",
              "mean_winning_class_confidence", "crossed_counting_line", "counting_line_names",
              "crossing_directions", "crossing_timestamps_seconds")
    write_csv(path / "vehicle_details.csv", fields, vehicle_rows())
    write_csv(path / "safety_alerts.csv", SAFETY_FIELDS, warnings)

    if legacy_job_id is not None:
        # The original video CLI explicitly accepts a separate crossings output path.
        write_csv(path / "traffic_events.csv", CROSSING_FIELDS, (
            {**event, "job_id": legacy_job_id, "class": traffic.tracks[event["track_id"]].label,
             "line_name": csv_text(lines[event["line_id"]].name)} for event in traffic.events
        ))


def analyze_video(source, output, job_id, config, *, filename=None, progress=None, cancelled=None,
                  inference_factory=Inference, model_path=None, legacy_crossings=False):
    """Decode, analyze and encode once. Callers publish the resulting staging directory."""
    source = Path(source)
    started = perf_counter()
    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError("Could not open the video. Try exporting it as an H.264 MP4.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fallback = not isfinite(fps) or not 1 <= fps <= 480
        fps = 25.0 if fallback else fps
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(reported) if isfinite(reported) and reported >= 1 else None
        ok, frame = cap.read()
        if not ok or frame is None or min(frame.shape[:2]) < 2:
            raise ValueError("The video contains no readable frames.")
        height, width = frame.shape[:2]
        if cancelled and cancelled():
            raise Cancelled()
        inference = inference_factory(config, model_path=model_path, fps=fps)
        video_path = output / "annotated.mp4"
        # H.264 plays in the browser. Pad odd dimensions without changing analysis coordinates.
        writer = write_frames(str(video_path), (width + width % 2, height + height % 2),
                              pix_fmt_in="bgr24", fps=fps, codec="libx264", macro_block_size=1,
                              quality=None, output_params=["-preset", "ultrafast", "-crf", "24",
                                                           "-threads", "2", "-movflags", "+faststart"])
        writer.send(None)
        traffic = TrafficAnalytics(lines=config.lines, low_max=config.low_max, medium_max=config.medium_max,
                                   hysteresis=config.crossing_hysteresis, max_gap=config.crossing_max_gap,
                                   roi=RoadRegion(config.roi, width, height) if config.roi else None,
                                   calibration=Calibration(config.calibration, width, height) if config.calibration else None,
                                   minimum_track_observations=config.minimum_track_observations)
        safety = SafetyAnalyzer(fps=fps, **config.safety.model_dump())
        signal = SignalReview(config.signals) if config.signals and config.safety.enabled else None
        stats = Counter()
        number, timestamp = 0, 0.0
        clock = SourceClock(fps)
        previous_density = None
        last_valid, last_update, last_jpeg = None, -1.0, None
        meta = {"model": config.model, "tracker": config.tracker, "device": inference.device,
                "source_fps": fps, "fps_fallback": fallback, "report_format": 2}

        def snapshot(final=False):
            elapsed = perf_counter() - started
            info = stats["ZONE_ENTRY_INFO"]
            return {**traffic.summary(final=final), **meta, "processing_seconds": round(elapsed, 3),
                    "processing_fps": round(number / elapsed, 2), "video_duration": round(timestamp + 1 / fps, 4),
                    "safety_events": sum(stats.values()), "safety_event_counts": dict(stats),
                    "informational_events": info, "safety_warnings": sum(stats.values()) - info}

        while ok:
            if cancelled and cancelled():
                raise Cancelled()
            previous = timestamp
            timestamp = clock.advance(cap.get(cv2.CAP_PROP_POS_MSEC))
            if previous_density is not None:
                traffic.density_time[previous_density] += timestamp - previous
            number += 1
            if frame is None or frame.shape[:2] != (height, width):
                raise ValueError("The video changes resolution mid-stream. Export it at a fixed resolution.")
            valid = valid_frame(frame)
            boxes, names = inference.update(frame, valid=valid)
            rows = observations(boxes, names) if valid else []
            crossings, _, previous_density = traffic.update_frame(
                number, boxes, names, timestamp=timestamp, size=(width, height), valid=valid,
                seconds_per_frame=0, rows=rows)
            emitted = safety.update(number, boxes, names, width, height, timestamp=timestamp,
                                    tracks=traffic.tracks, rows=rows)
            if signal:
                emitted += signal.update(frame if valid else None, timestamp,
                                         [event for event in crossings if event["frame"] == number], safety)
            stats.update(event["event_type"] for event in emitted)
            annotated = annotate(frame, rows, traffic, config) if valid else frame
            if valid:
                last_valid = annotated
            warnings = [event for event in emitted if event["severity"] == "WARNING"]
            if warnings:
                evidence = f"evidence_{number}.jpg"
                if cv2.imwrite(str(output / evidence), annotated):
                    for event in warnings:
                        event["evidence_path"] = evidence
                else:
                    log.warning("job_id=%s frame=%s evidence_write_failed", job_id, number)
            padded = cv2.copyMakeBorder(annotated, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT) \
                if height % 2 or width % 2 else annotated
            writer.send(padded)
            now = perf_counter()
            if progress and now - last_update >= .25:
                if valid:
                    encoded, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if encoded:
                        last_jpeg = jpeg.tobytes()
                progress(number, total, fps, snapshot(), last_jpeg)
                last_update = now
            ok, frame = cap.read()
        if cancelled and cancelled():
            raise Cancelled()
        writer.close()
        writer = None
        check = cv2.VideoCapture(str(video_path))
        try:
            if not check.read()[0]:
                raise ValueError("The analyzed video could not be encoded.")
        finally:
            check.release()
        if previous_density is not None:
            traffic.density_time[previous_density] += 1 / fps
        traffic.finalize_crossings()
        eligible = {(event["line_id"], str(event["track_id"])) for event in traffic.events}
        events = [event for event in safety.events if event["event_type"] != "POTENTIAL_RED_LIGHT_REVIEW"
                  or (event["region"], event["track_id_or_pair"]) in eligible]
        warnings = [{**event, "title": WARNING_TITLES[event["event_type"]]}
                    for event in events if event["severity"] == "WARNING"]
        stats = Counter(event["event_type"] for event in events)
        summary = snapshot(final=True)
        summary["track_confirmation"] = traffic.confirmation_summary()
        if total and number < total:
            summary["decode_note"] = f"Only {number} of the {total} reported frames could be read."
        if last_valid is not None:
            cv2.imwrite(str(output / "preview.jpg"), last_valid)
        export_reports(output, config, traffic, warnings, summary, filename or source.name,
                       legacy_job_id=job_id if legacy_crossings else None)
        return summary, warnings, total
    finally:
        cap.release()
        if writer is not None:
            writer.close()
