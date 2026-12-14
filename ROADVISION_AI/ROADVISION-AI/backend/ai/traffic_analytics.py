from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
from backend.ai.geometry import crossing, signed_distance

VEHICLES = ("car", "truck", "bus", "motorcycle", "bicycle")
DENSITIES = ("Low", "Medium", "High")


def valid_frame(image):
    """Reject undecodable or flat near-black/white frames. Keep textured empty roads."""
    if image is None or image.size == 0:
        return False
    if image.ndim != 3 or image.shape[2] != 3:
        return False
    low, high, _, _ = cv2.minMaxLoc(image.reshape(image.shape[0], -1))
    if high - low <= 2 and (high <= 12 or low >= 244):
        return False
    color = tuple(float(channel) for channel in image[0, 0])
    return cv2.countNonZero(cv2.inRange(image, color, color)) != image.shape[0] * image.shape[1]


@dataclass
class Track:
    id: int
    first_frame: int
    first_time: float
    last_frame: int = 0
    last_time: float = 0
    votes: Counter = field(default_factory=Counter)
    observations: Counter = field(default_factory=Counter)
    confidence_history: deque = field(default_factory=lambda: deque(maxlen=120))
    trajectory: deque = field(default_factory=lambda: deque(maxlen=120))
    speed: float | None = None
    speed_since: float | None = None
    speed_samples: deque = field(default_factory=lambda: deque(maxlen=5))
    confirmed: bool = False
    pending_crossings: list = field(default_factory=list)

    @property
    def label(self):
        vehicle_votes = [(name, score) for name, score in self.votes.items() if name in VEHICLES]
        if not vehicle_votes or self.votes["person"] > sum(score for _, score in vehicle_votes):
            return "person"
        return max(vehicle_votes, key=lambda vote: vote[1])[0]

    @property
    def confidence(self):
        return self.votes[self.label] / self.observations[self.label]


@dataclass
class LinePassage:
    previous: tuple | None = None
    side: int = 0
    candidate: tuple | None = None

    def observe(self, time, point, a, b, hysteresis, max_gap):
        distance = signed_distance(a, b, point)
        previous = self.previous
        self.previous = time, point
        stable = (1 if distance > 0 else -1) if abs(distance) >= hysteresis else 0
        if previous is None or time - previous[0] > max_gap:
            self.side, self.candidate = stable, None
            return None
        if not self.side or distance * self.side > 0:
            self.candidate = None
        elif distance * self.side < 0 and self.candidate is None:
            before, prior_point = previous
            fraction = crossing(prior_point, point, a, b)
            if fraction is not None:
                intersection = tuple(p + fraction * (q - p) for p, q in zip(prior_point, point))
                self.candidate = before, before + fraction * (time - before), intersection
        if not stable:
            return None
        candidate = self.candidate if self.side and stable != self.side else None
        self.side, self.candidate = stable, None
        return candidate


def observations(boxes, names):
    if boxes is None or len(boxes) == 0:
        return []
    def values(array):
        return (array.cpu() if hasattr(array, "cpu") else array).tolist()

    coords = values(boxes.xyxy)
    ids = (boxes.id if isinstance(boxes.id, list) else values(boxes.id.int())) if boxes.id is not None else [None] * len(coords)
    conf = values(boxes.conf) if getattr(boxes, "conf", None) is not None else [1] * len(coords)
    classes = values(boxes.cls)
    tracked, untracked = {}, []
    for track_id, cid, score, box in zip(ids, classes, conf, coords):
        label = names[int(cid)]
        if label not in (*VEHICLES, "person"):
            continue
        row = (track_id, label, score, box)
        if track_id is None:
            untracked.append(row)
        elif track_id not in tracked or score > tracked[track_id][2]:
            tracked[track_id] = row
    return [*tracked.values(), *untracked]


class TrafficAnalytics:
    def __init__(self, line_y=None, *, lines=(), low_max=5, medium_max=15,
                 hysteresis=4, max_gap=0.75, roi=None, calibration=None, minimum_track_observations=1):
        self.line_y = line_y
        self.lines = lines
        self.low_max, self.medium_max = low_max, medium_max
        self.hysteresis, self.max_gap = hysteresis, max_gap
        self.roi, self.calibration = roi, calibration
        self.minimum_track_observations = minimum_track_observations
        self.tracks = {}
        self.anchors = {}
        self.counted = set()
        self.crossers = set()
        self.line_totals = Counter()
        self.crossing_classes = Counter()
        self.events = []
        self.cumulative = Counter()
        self.unique = Counter()
        self.densities = Counter()
        self.density_time = Counter()
        self.frames = self.valid = self.vehicle_sum = self.road_sum = 0
        self.peak_vehicles = self.peak_objects = 0
        self.current_vehicles = self.current_objects = self.current_density = None
        self.occupancy = None
        self.occupancy_sum = 0
        self.last_valid_frame = None
        self.pixel_lines = {}

    def density_label(self, n):
        return "Low" if n <= self.low_max else "Medium" if n <= self.medium_max else "High"

    def update_frame(self, frame, boxes, names, *, timestamp=None, size=None, valid=True,
                     seconds_per_frame=1, rows=None):
        timestamp = frame / 30 if timestamp is None else timestamp
        self.frames += 1
        if not valid:
            return [], None, None
        self.valid += 1
        self.last_valid_frame = frame
        if rows is None:
            rows = observations(boxes, names)
        vehicles = sum(label in VEHICLES for _, label, _, _ in rows)
        density = self.density_label(vehicles)
        self.densities[density] += 1
        self.density_time[density] += seconds_per_frame
        self.vehicle_sum += vehicles
        self.road_sum += len(rows)
        self.current_vehicles, self.current_objects, self.current_density = vehicles, len(rows), density
        self.peak_vehicles = max(vehicles, self.peak_vehicles)
        self.peak_objects = max(len(rows), self.peak_objects)
        if self.roi is not None:
            self.occupancy = self.roi.coverage(box for _, label, _, box in rows if label in VEHICLES)
            self.occupancy_sum += self.occupancy
        new_events = []
        for track_id, label, score, box in rows:
            self.cumulative[label] += 1
            if track_id is None:
                continue
            track = self.tracks.get(track_id)
            if track is None:
                track = self.tracks[track_id] = Track(track_id, frame, timestamp)
                previous_label = None
            else:
                previous_label = track.label if track.confirmed else None
            track.votes[label] += score
            track.observations[label] += 1
            track.confidence_history.append((round(timestamp, 4), label, round(score, 4)))
            track.confirmed = track.confirmed or sum(track.observations.values()) >= self.minimum_track_observations
            if track.confirmed and previous_label != track.label:
                if previous_label is not None:
                    self.unique[previous_label] -= 1
                self.unique[track.label] += 1
            x1, y1, x2, y2 = box
            point = ((x1 + x2) / 2, y2)
            if self.calibration is not None:
                self.calibration.update(track, timestamp, point)
            track.trajectory.append((timestamp, *point))
            track.last_time, track.last_frame = timestamp, frame
            track.pending_crossings.extend(self._crossings(track, frame, timestamp, point, size, (y1 + y2) / 2))
            if track.confirmed:
                for event in track.pending_crossings:
                    self.crossers.add(track.id)
                    self.line_totals[event["line_id"], event["direction"]] += 1
                    self.crossing_classes[event["class"]] += 1
                    self.events.append(event)
                    new_events.append(event)
                track.pending_crossings.clear()
        return new_events, len(rows), density

    def _lines_for_size(self, size):
        if size in self.pixel_lines:
            return self.pixel_lines[size]
        if self.line_y is not None:
            lines = [("default", (0, self.line_y), (size[0] - 1 if size else 1e9, self.line_y))]
        elif size is not None:
            w, h = size
            lines = [(line.id, (line.start[0] * (w - 1), line.start[1] * (h - 1)),
                      (line.end[0] * (w - 1), line.end[1] * (h - 1))) for line in self.lines]
        else:
            lines = []
        self.pixel_lines[size] = lines
        return lines

    def _crossings(self, track, frame, timestamp, point, size, center_y):
        for line_id, a, b in self._lines_for_size(size):
            key = (track.id, line_id)
            if key in self.counted:
                continue
            passage = self.anchors.setdefault(key, LinePassage())
            contact = passage.observe(timestamp, point, a, b, self.hysteresis, self.max_gap)
            if contact is None or track.label not in VEHICLES:
                continue
            before, at, intersection = contact
            direction = "negative_to_positive" if passage.side > 0 else "positive_to_negative"
            event = {"frame": frame, "timestamp": round(at, 4),
                     "approach_timestamp": before, "track_id": track.id, "class": track.label,
                     "confidence": round(track.confidence, 3), "line_id": line_id, "direction": direction,
                     "center_x": round(point[0], 1), "center_y": round(center_y, 1),
                     "crossing_x": round(intersection[0], 1), "crossing_y": round(intersection[1], 1)}
            self.counted.add(key)
            self.anchors.pop(key, None)
            yield event

    def finalize_crossings(self):
        self.events = [event for event in self.events if self.tracks[event["track_id"]].label in VEHICLES]
        self.crossers = {event["track_id"] for event in self.events}
        self.line_totals = Counter((event["line_id"], event["direction"]) for event in self.events)
        self.crossing_classes = Counter(self.tracks[event["track_id"]].label for event in self.events)

    def confirmation_summary(self):
        return {"confirmed": sum(track.confirmed for track in self.tracks.values()),
                "short_vehicle_tracks": sum(not track.confirmed and track.label in VEHICLES
                                            for track in self.tracks.values()),
                "short_pedestrian_tracks": sum(not track.confirmed and track.label == "person"
                                               for track in self.tracks.values())}

    def summary(self, *, final=False):
        classes = {name: self.unique[name] for name in VEHICLES}
        average = self.vehicle_sum / self.valid if self.valid else None
        by_direction = Counter()
        by_line = {}
        for (line, direction), n in self.line_totals.items():
            by_direction[direction] += n
            by_line.setdefault(line, {})[direction] = n
        duration = sum(self.density_time.values())
        return {
            "frames_processed": self.frames, "valid_frames": self.valid,
            "invalid_frames": self.frames - self.valid, "last_valid_frame": self.last_valid_frame,
            "current_vehicles": self.current_vehicles, "objects_current_frame": self.current_objects,
            "current_density": self.current_density,
            "average_vehicles_per_frame": round(average, 2) if average is not None else None,
            "maximum_vehicles_per_frame": self.peak_vehicles if self.valid else None,
            "average_objects_per_frame": round(self.road_sum / self.valid, 2) if self.valid else None,
            "maximum_objects_in_one_frame": self.peak_objects if self.valid else None,
            "overall_density": self.density_label(average) if average is not None else None,
            "peak_density": self.density_label(self.peak_vehicles) if self.valid else None,
            "density_frame_percentages": {k: round(self.densities[k] / self.valid * 100, 2)
                                          for k in DENSITIES} if self.valid else {},
            "density_time_percentages": {k: round(self.density_time[k] / duration * 100, 2)
                                         for k in DENSITIES} if duration else {},
            "current_roi_occupancy_pct": self.occupancy,
            "average_roi_occupancy_pct": round(self.occupancy_sum / self.valid, 2)
            if self.valid and self.roi is not None else None,
            "unique_vehicles": sum(classes.values()), "unique_vehicle_classes": classes,
            "unique_pedestrians": self.unique["person"],
            "detected_class_instances": dict(self.cumulative),
            "cumulative_vehicle_detections": sum(self.cumulative[k] for k in VEHICLES),
            "pedestrians_seen_instances": self.cumulative["person"],
            "total_line_crossings": len(self.events), "unique_crossing_vehicles": len(self.crossers),
            "crossings_by_line": by_line, "crossings_by_direction": dict(by_direction),
            "crossings_by_class": dict(Counter(self.tracks[event["track_id"]].label for event in self.events)
                                       if final else self.crossing_classes),
        }
