from collections import deque
from math import hypot

from backend.ai.traffic_analytics import VEHICLES, observations


class SafetyAnalyzer:
    """Time-based, image-space review rules scoped to one monitoring region."""

    def __init__(self, zone=(0.25, 0.35, 0.75, 0.95), expected_direction=None,
                 proximity_pixels=70, proximity_min_frames=5, wrong_way_min_pixels=35,
                 wrong_way_window=8, event_cooldown_frames=30, *, fps=30,
                 persistence=None, cooldown=None, enabled=True, record_zone_observations=True):
        l, t, r, b = zone
        if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
            raise ValueError("Safety zone requires normalized left, top, right, bottom coordinates.")
        if expected_direction not in (None, "up", "down", "left", "right"):
            raise ValueError("Expected direction must be up, down, left or right.")
        if min(proximity_pixels, wrong_way_min_pixels, fps) <= 0 or proximity_min_frames < 2:
            raise ValueError("Safety thresholds must be positive.")
        self.zone, self.expected = zone, expected_direction
        self.enabled, self.record_zone_observations = enabled, record_zone_observations
        self.proximity, self.wrong_min = proximity_pixels, wrong_way_min_pixels
        self.fps = fps
        self.persistence = (proximity_min_frames - 1) / fps if persistence is None else persistence
        self.direction_window = (wrong_way_window - 1) / 30
        self.cooldown = event_cooldown_frames / fps if cooldown is None else cooldown
        self.zone_seen, self.history = set(), {}
        self.episodes, self.last_event = {}, {}
        self.last_time = None
        self.events = []

    def emit(self, frame, time, kind, ids, label, severity, details, region="monitoring_zone"):
        event = {"frame": frame, "timestamp": round(time, 4), "event_type": kind,
                 "track_id_or_pair": ":".join(map(str, ids)), "class": label,
                 "severity": severity, "confidence": "LOW", "details": details,
                 "region": region, "evidence_path": ""}
        self.events.append(event)
        return event

    def update(self, frame, boxes, names, width, height, *, timestamp=None, tracks=None, rows=None):
        if not self.enabled:
            return []
        time = (frame - 1) / self.fps if timestamp is None else timestamp
        if self.last_time is not None and time - self.last_time > max(.5, 3 / self.fps):
            self.episodes.clear()
            self.history.clear()
        self.last_time = time
        l, t, r, b = self.zone
        people, vehicles, active, emitted = {}, {}, {}, []
        if rows is None:
            rows = observations(boxes, names)
        for tid, label, _, (x1, y1, x2, y2) in rows:
            if tid is None or (tracks is not None and not tracks[tid].confirmed):
                continue
            label = tracks[tid].label if tracks is not None else label
            point = ((x1 + x2) / 2, y2)
            x, y = point
            if not (l * width <= x <= r * width and t * height <= y <= b * height):
                continue
            if self.record_zone_observations and tid not in self.zone_seen:
                self.zone_seen.add(tid)
                emitted.append(self.emit(frame, time, "ZONE_ENTRY_INFO", (tid,), label, "INFO",
                                         "Tracked road user observed inside the monitoring zone."))
            if label == "person":
                people[tid] = point
            elif label in VEHICLES:
                vehicles[tid] = point
                if self.expected:
                    axis = 0 if self.expected in ("left", "right") else 1
                    history = self.history.setdefault(tid, deque())
                    history.append((time, point[axis]))
                    cutoff = time - self.direction_window
                    while len(history) > 1 and history[1][0] <= cutoff:
                        history.popleft()
                    if len(history) > 1 and history[0][0] <= cutoff:
                        old_time, old_position = history[0]
                        next_time, next_position = history[1]
                        baseline = old_position + (next_position - old_position) * (
                            (cutoff - old_time) / (next_time - old_time))
                        sign = 1 if self.expected in ("down", "right") else -1
                        if (point[axis] - baseline) * sign <= -self.wrong_min:
                            active["DIRECTION_REVIEW", (tid,)] = (
                                label, f"Image motion opposed the configured {self.expected} direction.")
        for tid in self.history.keys() - vehicles.keys():
            del self.history[tid]
        for pid, (px, py) in people.items():
            for vid, (vx, vy) in vehicles.items():
                key = ("PERSISTENT_PROXIMITY_REVIEW", (pid, vid))
                distance = hypot(px - vx, py - vy)
                alerted = self.episodes.get(key, (0, False))[1]
                threshold = self.proximity * (1.2 if alerted else 1)
                if distance <= threshold:
                    active[key] = ("person+vehicle",
                                   "A person and vehicle stayed close together in the video. "
                                   f"They were about {distance:.0f} pixels apart when the alert appeared.")
        for key in self.episodes.keys() - active.keys():
            del self.episodes[key]
        for (kind, ids), (label, details) in active.items():
            key = kind, ids
            start, alerted = self.episodes.setdefault(key, (time, False))
            if (not alerted and time - start + 1e-8 >= self.persistence
                    and time - self.last_event.get(key, -float("inf")) >= self.cooldown):
                self.episodes[key] = start, True
                self.last_event[key] = time
                emitted.append(self.emit(frame, time, kind, ids, label, "WARNING", details))
        return emitted
