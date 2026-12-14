from collections import defaultdict, deque
from math import hypot


class SafetyAnalyzer:
    """Conservative, explainable image-space safety event analyzer.

    Zone entry is informational only. Proximity requires persistent observations.
    Wrong-way analysis is disabled unless a camera-specific expected direction is set.
    These rules are not calibrated collision-risk estimates.
    """
    VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}

    def __init__(self, zone=(0.25, 0.35, 0.75, 0.95), expected_direction=None,
                 proximity_pixels=70, proximity_min_frames=5,
                 wrong_way_min_pixels=35, wrong_way_window=8,
                 event_cooldown_frames=30):
        l, t, r, b = zone
        if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
            raise ValueError("Zone must be normalized LEFT TOP RIGHT BOTTOM values from 0 to 1.")
        if expected_direction not in (None, "up", "down"):
            raise ValueError("Expected direction must be up, down, or None.")
        if proximity_pixels <= 0 or proximity_min_frames < 2:
            raise ValueError("Proximity threshold must be positive and min frames at least 2.")
        if wrong_way_min_pixels <= 0 or wrong_way_window < 2 or event_cooldown_frames < 1:
            raise ValueError("Wrong-way threshold/window and cooldown must be positive.")
        self.zone = tuple(map(float, zone))
        self.expected = expected_direction
        self.proximity = float(proximity_pixels)
        self.proximity_min_frames = int(proximity_min_frames)
        self.wrong_min = float(wrong_way_min_pixels)
        self.wrong_window = int(wrong_way_window)
        self.cooldown = int(event_cooldown_frames)
        self.history = defaultdict(lambda: deque(maxlen=self.wrong_window))
        self.zone_seen = set()
        self.wrong_last_event = {}
        self.pair_streak = defaultdict(int)
        self.pair_last_event = {}
        self.events = []

    def _event(self, frame, kind, track, cls, severity, confidence, details):
        event = {
            "frame": int(frame), "event_type": kind, "track_id_or_pair": str(track),
            "class": cls, "severity": severity, "confidence": confidence,
            "details": details
        }
        self.events.append(event)
        return event

    def update(self, frame, boxes, names, width, height):
        emitted = []
        if boxes is None or len(boxes) == 0:
            self.pair_streak.clear()
            return emitted

        coords = boxes.xyxy.cpu().tolist()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
        classes = boxes.cls.int().cpu().tolist()
        l, t, r, b = self.zone
        zone = (l * width, t * height, r * width, b * height)
        persons, vehicles, active_pairs = [], [], set()

        for tid, cid, xyxy in zip(ids, classes, coords):
            x1, y1, x2, y2 = xyxy
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            label = names[int(cid)]
            tid = int(tid) if tid is not None else None

            if label == "person":
                persons.append((tid, cx, cy))
            elif label in self.VEHICLES:
                vehicles.append((tid, cx, cy))

            if tid is None:
                continue

            # Zone entry is logged as INFO, never labelled as danger by itself.
            inside = zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]
            if inside and tid not in self.zone_seen:
                self.zone_seen.add(tid)
                emitted.append(self._event(
                    frame, "ZONE_ENTRY_INFO", tid, label, "INFO", "LOW",
                    "Object centre entered the configured region; this alone is not evidence of danger."
                ))

            # Wrong-way heuristic only runs when the operator configures a camera direction.
            if label in self.VEHICLES and self.expected:
                hist = self.history[tid]
                hist.append((frame, cy))
                if len(hist) >= self.wrong_window:
                    displacement = cy - hist[0][1]
                    wrong = ((self.expected == "down" and displacement <= -self.wrong_min) or
                             (self.expected == "up" and displacement >= self.wrong_min))
                    last = self.wrong_last_event.get(tid, -10**9)
                    if wrong and frame - last >= self.cooldown:
                        self.wrong_last_event[tid] = frame
                        emitted.append(self._event(
                            frame, "DIRECTION_REVIEW", tid, label, "WARNING", "LOW",
                            f"Vertical image displacement {displacement:.1f}px opposes configured "
                            f"'{self.expected}' direction. Review lane/camera calibration; not a confirmed violation."
                        ))

        # Persistent proximity only: require consecutive frames, then one event per episode.
        for pid, px, py in persons:
            if pid is None:
                continue
            for vid, vx, vy in vehicles:
                if vid is None:
                    continue
                pair = (pid, vid)
                dist = hypot(px - vx, py - vy)
                active_pairs.add(pair)
                if dist <= self.proximity:
                    self.pair_streak[pair] += 1
                    streak = self.pair_streak[pair]
                    last = self.pair_last_event.get(pair, -10**9)
                    if streak == self.proximity_min_frames and frame - last >= self.cooldown:
                        self.pair_last_event[pair] = frame
                        emitted.append(self._event(
                            frame, "PERSISTENT_PROXIMITY_REVIEW", f"{pid}:{vid}",
                            "person+vehicle", "WARNING", "LOW",
                            f"Centres remained within {self.proximity:.1f}px for "
                            f"{streak} consecutive frames (current {dist:.1f}px). "
                            "Image-space proximity only; review video manually."
                        ))
                else:
                    # Hysteresis prevents flicker from repeatedly opening an episode.
                    if dist > self.proximity * 1.2:
                        self.pair_streak[pair] = 0

        # Missing pairs break continuity; no warning is inferred across gaps.
        for pair in list(self.pair_streak):
            if pair not in active_pairs:
                self.pair_streak[pair] = 0
        return emitted
