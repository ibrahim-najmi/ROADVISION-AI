from math import hypot
from statistics import median

import cv2
import numpy as np


def calibration_matrix(image_points, ground_points):
    image = np.asarray(image_points, dtype=np.float32)
    ground = np.asarray(ground_points, dtype=np.float32)
    for points in (image, ground):
        contour = points.reshape(-1, 1, 2)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Calibration needs four finite image and ground point pairs.")
        if not cv2.isContourConvex(contour) or abs(cv2.contourArea(contour)) < 0.0001:
            raise ValueError("Calibration points must form a convex quadrilateral in perimeter order.")
    matrix = cv2.getPerspectiveTransform(image, ground)
    denominator = image @ matrix[2, :2] + matrix[2, 2]
    if (not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e8
            or np.any(abs(denominator) < 1e-8) or np.any(denominator * denominator[0] <= 0)):
        raise ValueError("Calibration points produce an unstable perspective transform.")
    return matrix


class Calibration:
    def __init__(self, config, width, height):
        self.matrix = calibration_matrix(config.image_points, config.ground_points_m)
        self.polygon = np.asarray(config.image_points, dtype=np.float32)
        self.scale = width - 1, height - 1

    def project(self, point):
        pixel = [a / b for a, b in zip(point, self.scale)]
        if cv2.pointPolygonTest(self.polygon, pixel, False) < 0:
            return None
        projected = self.matrix @ [*pixel, 1.0]
        return projected[:2] / projected[2]

    def update(self, track, time, point):
        from backend.ai.traffic_analytics import VEHICLES

        track.speed = None
        current = self.project(point) if track.label in VEHICLES else None
        if current is None:
            track.speed_samples.clear()
            track.speed_since = None
            return
        if track.speed_since is None or time - track.last_time > 0.35:
            track.speed_samples.clear()
            track.speed_since = time
            return
        for previous_time, x, y in reversed(track.trajectory):
            if previous_time < track.speed_since:
                break
            elapsed = time - previous_time
            if elapsed < 0.25:
                continue
            previous = self.project((x, y))
            if previous is None or elapsed > 0.8:
                track.speed_samples.clear()
                return
            speed = hypot(*(current - previous)) / elapsed * 3.6
            if speed > 180:
                track.speed_samples.clear()
                track.speed_since = time
                return
            track.speed_samples.append(speed)
            if len(track.speed_samples) >= 3:
                track.speed = round(median(track.speed_samples), 1)
            return


class RoadRegion:
    """Fraction of the image-space road polygon covered by detection rectangles."""

    def __init__(self, points, width, height):
        scale = min(1, 320 / max(width, height))
        w, h = max(2, round(width * scale)), max(2, round(height * scale))
        self.box_scale = np.array([(w - 1) / (width - 1), (h - 1) / (height - 1)] * 2)
        self.mask = np.zeros((h, w), dtype=np.uint8)
        polygon = np.rint(np.asarray(points) * [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(self.mask, [polygon], 1)
        self.area = int(self.mask.sum())

    def coverage(self, boxes):
        coverage = np.zeros_like(self.mask)
        for box in boxes:
            x1, y1, x2, y2 = np.rint(np.asarray(box) * self.box_scale).astype(int)
            cv2.rectangle(coverage, (x1, y1), (x2, y2), 1, thickness=-1)
        return round(100 * int((coverage & self.mask).sum()) / self.area, 2) if self.area else 0.0


def signal_color(frame, region):
    """Read a tight signal-head crop. Ambiguous or dark crops stay unknown."""
    if frame is None:
        return "unknown"
    h, w = frame.shape[:2]
    l, t, r, b = region
    crop = frame[int(t * h):int(b * h), int(l * w):int(r * w)]
    if min(crop.shape[:2]) < 4:
        return "unknown"
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    lit = (saturation >= 130) & (value >= 170)
    scores = {
        "red": int(np.count_nonzero(lit & ((hue <= 10) | (hue >= 170)))),
        "yellow": int(np.count_nonzero(lit & (15 <= hue) & (hue <= 38))),
        "green": int(np.count_nonzero(lit & (43 <= hue) & (hue <= 95))),
    }
    first, second, _ = sorted(scores, key=scores.get, reverse=True)
    return first if scores[first] >= max(4, hue.size * 0.015, 2.5 * scores[second]) else "unknown"


class SignalReview:
    def __init__(self, signals):
        self.signals = {signal.line_id: signal for signal in signals}
        self.states = {}
        self.red_since = {}
        self.reviewed = set()
        self.last_time = None

    def update(self, frame, time, crossings, safety):
        warnings = []
        if self.last_time is not None and time - self.last_time > max(.5, 3 / safety.fps):
            self.red_since.clear()
        self.last_time = time
        for line, signal in self.signals.items():
            state = signal_color(frame, signal.region)
            self.states[line] = state
            if state == "red":
                self.red_since.setdefault(line, time)
            else:
                self.red_since.pop(line, None)
        for event in crossings:
            line = event["line_id"]
            signal = self.signals.get(line)
            key = line, event["track_id"]
            if (signal is None or key in self.reviewed or signal.permitted_turn or event["direction"] != signal.direction
                    or self.states.get(line) != "red"
                    or event["approach_timestamp"] < self.red_since[line] + signal.red_seconds):
                continue
            self.reviewed.add(key)
            warnings.append(safety.emit(
                event["frame"], event["timestamp"], "POTENTIAL_RED_LIGHT_REVIEW", (event["track_id"],),
                event["class"], "WARNING", "Configured stop line crossed after a stable red indication.",
                region=line))
        return warnings
