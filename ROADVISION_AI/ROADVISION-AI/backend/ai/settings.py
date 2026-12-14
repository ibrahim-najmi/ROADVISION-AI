from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.ai.geometry import segments_intersect

Unit = Annotated[float, Field(ge=0, le=1)]
Point = tuple[Unit, Unit]
Direction = Literal["negative_to_positive", "positive_to_negative"]
CLASSES = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
MODELS = ("yolo11n", "yolo11s", "yolo11m")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CountingLine(Settings):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    name: str = Field(min_length=1, max_length=50)
    start: Point
    end: Point
    negative_to_positive_name: str = Field("Direction 1", min_length=1, max_length=50)
    positive_to_negative_name: str = Field("Direction 2", min_length=1, max_length=50)

    @model_validator(mode="after")
    def check_segment(self):
        if self.start == self.end:
            raise ValueError("Counting line needs two distinct endpoints.")
        return self


class SafetySettings(Settings):
    enabled: bool = True
    record_zone_observations: bool = False
    zone: tuple[Unit, Unit, Unit, Unit] = (0.25, 0.35, 0.75, 0.95)
    proximity_pixels: float = Field(70, gt=0, le=1000)
    persistence: float = Field(0.3, gt=0, le=30)
    cooldown: float = Field(2, ge=0, le=300)
    expected_direction: Literal["up", "down", "left", "right"] | None = None
    wrong_way_min_pixels: float = Field(35, gt=0, le=1000)

    @model_validator(mode="after")
    def check_zone(self):
        l, t, r, b = self.zone
        if l >= r or t >= b:
            raise ValueError("Safety zone needs left < right and top < bottom.")
        return self


class Signal(Settings):
    line_id: str
    region: tuple[Unit, Unit, Unit, Unit]
    direction: Direction
    permitted_turn: bool = False
    red_seconds: float = Field(0.25, gt=0, le=10)

    @model_validator(mode="after")
    def check_region(self):
        l, t, r, b = self.region
        if l >= r or t >= b:
            raise ValueError("Signal region needs left < right and top < bottom.")
        return self


class CalibrationSettings(Settings):
    image_points: list[Point] = Field(min_length=4, max_length=4)
    ground_points_m: list[tuple[float, float]] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def check_geometry(self):
        from backend.ai.camera import calibration_matrix

        calibration_matrix(self.image_points, self.ground_points_m)
        return self


def default_lines():
    return [CountingLine(id="default", name="Main counting line", start=(0, 0.70), end=(1, 0.70),
                         negative_to_positive_name="Downward", positive_to_negative_name="Upward")]


class AnalysisSettings(Settings):
    model: Literal["yolo11n", "yolo11s", "yolo11m"] = "yolo11n"
    tracker: Literal["bytetrack", "botsort"] = "bytetrack"
    confidence: float = Field(0.35, ge=0.01, le=1)
    iou: float = Field(0.7, gt=0, le=1)
    image_size: Literal[640, 960] = 640
    classes: list[Literal["person", "bicycle", "car", "motorcycle", "bus", "truck"]] = Field(
        default_factory=lambda: list(CLASSES), min_length=1, max_length=6)
    tracker_buffer: int = Field(30, ge=1, le=300)
    tracker_match: float = Field(0.8, gt=0, le=1)
    tracker_low_confidence: float = Field(0.1, ge=0.01, le=1)
    minimum_track_observations: int = Field(3, ge=1, le=30)
    show_tracking_ids: bool = True
    show_monitoring_zone: bool = False
    trajectories: bool = False
    lines: list[CountingLine] = Field(default_factory=default_lines, max_length=20)
    crossing_hysteresis: float = Field(4, ge=1, le=100)
    crossing_max_gap: float = Field(0.75, gt=0, le=5)
    low_max: int = Field(5, ge=0, le=1000)
    medium_max: int = Field(15, ge=1, le=2000)
    roi: list[Point] | None = Field(None, min_length=3, max_length=30)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    signals: list[Signal] = Field(default_factory=list, max_length=20)
    calibration: CalibrationSettings | None = None

    @model_validator(mode="after")
    def check_configuration(self):
        if self.low_max >= self.medium_max:
            raise ValueError("Medium density maximum must exceed low density maximum.")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("Detection classes must be unique.")
        ids = {line.id for line in self.lines}
        signal_ids = {signal.line_id for signal in self.signals}
        if (len(ids) != len(self.lines) or len(signal_ids) != len(self.signals)
                or not signal_ids.issubset(ids)):
            raise ValueError("Each signal needs a distinct, configured stop line ID.")
        if self.roi:
            if len(set(self.roi)) != len(self.roi):
                raise ValueError("Road region vertices must be distinct.")
            edges = list(zip(self.roi, self.roi[1:] + self.roi[:1]))
            area = abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in edges)) / 2
            if area < 0.0001 or any(
                segments_intersect(a, b, c, d)
                for i, (a, b) in enumerate(edges) for j, (c, d) in enumerate(edges)
                if i + 1 < j and (i, j) != (0, len(edges) - 1)
            ):
                raise ValueError("Road region must be a simple polygon with a usable area.")
        return self
