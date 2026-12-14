from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np


@dataclass
class TrackedBoxes:
    xyxy: np.ndarray
    cls: np.ndarray
    conf: np.ndarray
    id: list

    def __len__(self):
        return len(self.id)


class Inference:
    """Reuse detector weights. Each video owns its tracker and ID mapping."""

    models = {}
    lock = Lock()
    tracker_lock = Lock()

    def __init__(self, settings, model_path=None, fps=30):
        import torch
        from ultralytics import YOLO
        from ultralytics.trackers.basetrack import BaseTrack
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker

        from backend.ai.settings import CLASSES

        self.settings = settings
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.classes = [CLASSES[name] for name in settings.classes]
        weight = Path(model_path or Path(__file__).resolve().parents[2] / f"{settings.model}.pt").resolve()
        try:
            with self.lock:
                if (weight, self.device) not in self.models:
                    if self.device == "cpu":
                        torch.set_num_threads(min(4, torch.get_num_threads()))
                    self.models[weight, self.device] = YOLO(str(weight))
                self.model = self.models[weight, self.device]
        except Exception as exc:
            raise RuntimeError(f"Could not load {weight.name}. Check the weights file or allow its official download.") from exc

        tracker_class = BYTETracker if settings.tracker == "bytetrack" else BOTSORT

        high = settings.confidence
        args = SimpleNamespace(
            tracker_type=settings.tracker, track_high_thresh=high,
            track_low_thresh=min(settings.tracker_low_confidence, high),
            new_track_thresh=high, track_buffer=settings.tracker_buffer,
            match_thresh=settings.tracker_match, fuse_score=True, gmc_method="sparseOptFlow",
            proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False,
            model="auto", device=self.device,
        )
        # Older releases scale track_buffer by frame_rate / 30 internally.
        kwargs = {"frame_rate": 30} if "frame_rate" in signature(tracker_class).parameters else {}
        with self.tracker_lock:
            # Older releases reset a process-wide allocator in the constructor.
            # Preserve its high-water mark. Newer releases initialize a tracker-local allocator.
            counter = getattr(BaseTrack, "_count", None)
            try:
                self.tracker = tracker_class(args=args, **kwargs)
            finally:
                if counter is not None:
                    BaseTrack._count = max(counter, BaseTrack._count)
        self.ids = {}

    def update(self, frame, *, valid=True):
        from ultralytics.engine.results import Boxes

        if valid:
            with self.lock:
                result = self.model.predict(
                    frame, classes=self.classes, device=self.device, iou=self.settings.iou,
                    imgsz=self.settings.image_size, conf=min(self.settings.confidence,
                    self.settings.tracker_low_confidence), verbose=False)[0]
            boxes = result.boxes.cpu().numpy()
        else:
            boxes = Boxes(np.empty((0, 6), dtype=np.float32), frame.shape[:2])
        with self.tracker_lock:
            tracked = self.tracker.update(boxes, frame if valid else None)
        assigned = {}
        for row in tracked:
            index, global_id = int(row[-1]), int(row[4])
            assigned[index] = self.ids.setdefault(global_id, len(self.ids) + 1)
        # A low-confidence observation can retain a confirmed track through occlusion.
        keep = [i for i, score in enumerate(boxes.conf) if score >= self.settings.confidence or i in assigned]
        return TrackedBoxes(boxes.xyxy[keep], boxes.cls[keep], boxes.conf[keep],
                            [assigned.get(i) for i in keep]), self.model.names
