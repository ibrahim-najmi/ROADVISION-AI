import asyncio
import csv
import io
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile
from pydantic import ValidationError

from backend.ai.camera import Calibration, RoadRegion, SignalReview, signal_color
from backend.ai.pipeline import Cancelled, SourceClock, analyze_video
from backend.ai.safety_analyzer import SafetyAnalyzer
from backend.ai.settings import AnalysisSettings, CalibrationSettings, CountingLine, Signal
from backend.ai.tracking import Inference, TrackedBoxes
from backend.ai.traffic_analytics import TrafficAnalytics, valid_frame

NAMES = {0: "person", 2: "car", 7: "truck"}
HORIZONTAL = CountingLine(id="h", name="Horizontal", start=(0, .5), end=(1, .5))
VERTICAL = CountingLine(id="v", name="Vertical", start=(.5, 0), end=(.5, 1))
DIAGONAL = CountingLine(id="d", name="Diagonal", start=(0, 1), end=(1, 0))


def boxes(*entries):
    return TrackedBoxes(np.asarray([[x - 4, y - 12, x + 4, y] for _, _, x, y, _ in entries]),
                        np.asarray([cls for _, cls, *_ in entries]),
                        np.asarray([score for *_, score in entries]), [tid for tid, *_ in entries])


def image():
    frame = np.full((120, 160, 3), 90, np.uint8)
    frame[20:30, 20:100] = 110
    return frame


class TrafficTests(unittest.TestCase):
    def test_short_tracks_are_excluded_and_early_crossings_wait_for_confirmation(self):
        traffic = TrafficAnalytics(lines=[HORIZONTAL], minimum_track_observations=3)
        rows = [boxes((1,2,40,45,.9), (2,0,10,10,.8), (3,7,90,12,.8)),
                boxes((1,2,40,55,.9)), boxes((1,7,40,57,.65))]
        for frame, detections in enumerate(rows,1):
            traffic.update_frame(frame,detections,NAMES,size=(101,101))
            if frame < 3:
                self.assertEqual(traffic.summary()["unique_vehicles"],0)
                self.assertEqual(traffic.events,[])
        summary = traffic.summary()
        self.assertEqual(summary["unique_vehicles"],1)
        self.assertEqual(summary["unique_pedestrians"],0)
        self.assertEqual(summary["unique_vehicle_classes"]["car"],1)
        self.assertEqual(summary["unique_crossing_vehicles"],1)
        self.assertEqual(traffic.events[0]["frame"],2)
        self.assertEqual(traffic.confirmation_summary()["short_vehicle_tracks"],1)
        self.assertEqual(traffic.confirmation_summary()["short_pedestrian_tracks"],1)

    def test_vehicle_type_votes_do_not_split_vehicle_group(self):
        traffic = TrafficAnalytics()
        for frame, cls in enumerate((2, 7, 0, 2, 7, 0, 0), 1):
            traffic.update_frame(frame, boxes((1, cls, 10, 10, .9)), NAMES)
        self.assertEqual(traffic.summary()["unique_vehicles"], 1)
        self.assertEqual(traffic.summary()["unique_pedestrians"], 0)

    def test_finite_segment_uses_adjacent_observations_and_hysteresis(self):
        line = CountingLine(id="short", name="Short", start=(.3,.5), end=(.7,.5))
        traffic = TrafficAnalytics(lines=[line])
        path = [(40,45),(75,49),(75,51),(40,55)]
        for frame, (x,y) in enumerate(path,1):
            traffic.update_frame(frame,boxes((1,2,x,y,.9)),NAMES,size=(101,101),timestamp=frame*.3)
        self.assertEqual(traffic.events, [])
        path = [(40,45),(40,49),(40,50),(45,51),(45,58)]
        for frame, (x,y) in enumerate(path,1):
            traffic.update_frame(frame,boxes((2,2,x,y,.9)),NAMES,size=(101,101),timestamp=frame*.3)
        event, = traffic.events
        self.assertEqual((event["frame"],event["timestamp"]), (5,.9))
        self.assertEqual((event["crossing_x"],event["crossing_y"]), (40,50))
        self.assertEqual(event["center_y"],52)

    def test_source_clock_rebases_and_recovers_after_a_missing_timestamp(self):
        clock = SourceClock(10)
        times = [clock.advance(value) for value in (5000,5100,float("nan"),5350,5400)]
        np.testing.assert_allclose(times, [0,.1,.2,.35,.4])

    def test_confidence_voting_duplicate_rows_and_untracked_detections(self):
        traffic = TrafficAnalytics()
        traffic.update_frame(1, boxes((4, 7, 20, 20, .35), (4, 2, 20, 20, .95),
                                      (None, 7, 80, 20, .9)), NAMES)
        traffic.update_frame(2, boxes((4, 7, 20, 30, .8), (8, 0, 40, 30, .95)), NAMES)
        traffic.update_frame(3, boxes((4, 2, 20, 35, .94)), NAMES)
        summary = traffic.summary()
        self.assertEqual(summary["unique_vehicles"], 1)
        self.assertEqual(summary["unique_vehicle_classes"]["car"], 1)
        self.assertEqual(sum(summary["unique_vehicle_classes"].values()), 1)
        self.assertEqual(summary["cumulative_vehicle_detections"], 4)
        self.assertEqual(summary["unique_pedestrians"], 1)
        self.assertEqual(traffic.tracks[4].observations, {"car": 2, "truck": 1})
        self.assertEqual(len(traffic.tracks[4].trajectory), 3)
        self.assertEqual(TrafficAnalytics().summary()["unique_vehicles"], 0)

    def test_class_reassignment_does_not_duplicate_vehicle(self):
        traffic = TrafficAnalytics()
        for frame, cls, confidence in [(1, 7, .42), (2, 2, .9), (3, 0, .8)]:
            traffic.update_frame(frame, boxes((1, cls, 40, 40, confidence)), NAMES)
        self.assertEqual(traffic.summary()["unique_vehicle_classes"]["car"], 1)
        self.assertEqual(traffic.summary()["unique_vehicle_classes"]["truck"], 0)

    def test_horizontal_vertical_diagonal_and_bidirectional(self):
        traffic = TrafficAnalytics(lines=[HORIZONTAL, VERTICAL, DIAGONAL])
        for frame, x, y in [(1, 20, 20), (2, 80, 80), (3, 20, 20)]:
            traffic.update_frame(frame, boxes((1, 2, x, y, .9), (2, 7, 100-x, 100-y, .9)),
                                 NAMES, size=(101, 101))
        summary = traffic.summary()
        self.assertEqual(summary["total_line_crossings"], 6)
        self.assertEqual(summary["unique_crossing_vehicles"], 2)
        self.assertEqual(summary["crossings_by_line"]["v"],
                         {"negative_to_positive": 1, "positive_to_negative": 1})
        self.assertEqual({row["line_id"] for row in traffic.events}, {"h", "v", "d"})

    def test_jitter_outside_segment_and_long_occlusion(self):
        line = CountingLine(id="short", name="Short", start=(.3, .5), end=(.7,.5))
        traffic = TrafficAnalytics(lines=[line])
        for frame, time, x, y in [(1, 0, 10, 30), (2, .1, 10, 70), (3, .2, 50, 49),
                                  (4, .3, 50, 51), (5, 2, 50, 30), (6, 4, 50, 70)]:
            traffic.update_frame(frame, boxes((1, 2, x, y, .9)), NAMES, size=(101,101), timestamp=time)
        self.assertEqual(traffic.events, [])

    def test_density_black_and_empty_road(self):
        self.assertFalse(valid_frame(np.zeros((5,5,3), dtype=np.uint8)))
        self.assertFalse(valid_frame(np.full((5,5,3),255, dtype=np.uint8)))
        self.assertFalse(valid_frame(None))
        self.assertTrue(valid_frame(image()))
        traffic = TrafficAnalytics(low_max=0, medium_max=1)
        traffic.update_frame(1, None, NAMES)
        traffic.update_frame(2, boxes((1,2,10,10,.9),(2,7,30,30,.9)), NAMES, seconds_per_frame=3)
        traffic.update_frame(3, None, NAMES, valid=False)
        result = traffic.summary()
        self.assertEqual((result["frames_processed"], result["valid_frames"], result["invalid_frames"]), (3,2,1))
        self.assertEqual(result["average_vehicles_per_frame"], 1)
        self.assertEqual(result["current_vehicles"], 2)
        self.assertEqual(result["last_valid_frame"], 2)
        self.assertEqual(result["overall_density"], "Medium")
        self.assertEqual(result["density_time_percentages"]["High"], 75)

    def test_roi_uses_box_union(self):
        region = RoadRegion([(0,0),(1,0),(1,1),(0,1)], 101, 101)
        self.assertEqual(region.coverage([(10,10,40,40)]),region.coverage([(10,10,40,40)] * 2))


class ReviewTests(unittest.TestCase):
    def test_proximity_must_remain_within_threshold_before_first_warning(self):
        safety = SafetyAnalyzer(zone=(0,0,1,1), proximity_pixels=50, persistence=.2)
        for frame, x in enumerate((69,76,77,70,68,67,74), 1):
            safety.update(frame, boxes((1,0,20,40,.8),(2,2,x,40,.9)),
                          NAMES,100,100,timestamp=frame*.1)
        warnings = [event["timestamp"] for event in safety.events if event["severity"] == "WARNING"]
        self.assertEqual(warnings,[.6])

    def test_wrong_way_window_measures_same_motion_at_different_frame_rates(self):
        for fps in (15, 60):
            with self.subTest(fps=fps):
                safety = SafetyAnalyzer(zone=(0,0,1,1), expected_direction="right",
                                        persistence=.1, wrong_way_min_pixels=20, fps=fps)
                for frame in range(fps):
                    time = frame/fps
                    safety.update(frame+1,boxes((1,2,110-100*time,50,.9)),
                                  NAMES,120,120,timestamp=time)
                self.assertEqual(sum(event["event_type"] == "DIRECTION_REVIEW" for event in safety.events), 1)

    def test_elapsed_time_persistence_and_episode_deduplication(self):
        safety = SafetyAnalyzer(zone=(0,0,1,1), persistence=.25, cooldown=.5)
        detections = boxes((1,0,30,40,.8),(2,2,45,45,.9))
        for frame, timestamp in enumerate([0,.1,.24,.25,.5,1], 1):
            safety.update(frame, detections, NAMES, 100, 100, timestamp=timestamp)
        warnings = [event for event in safety.events if event["severity"] == "WARNING"]
        self.assertEqual([event["timestamp"] for event in warnings], [.25])
        self.assertEqual(len(safety.events), 3)

    def test_signal_unknown_transition_exception_and_stable_red(self):
        red = np.zeros((30,30,3), np.uint8)
        red[3:10, 10:20] = (0,0,255)
        green = np.zeros_like(red)
        green[20:27, 10:20] = (0,255,0)
        unknown = np.zeros_like(red)
        self.assertEqual(signal_color(green,(0,0,1,1)), "green")
        self.assertEqual(signal_color(unknown,(0,0,1,1)), "unknown")
        self.assertEqual(signal_color(red + green,(0,0,1,1)), "unknown")
        safety = SafetyAnalyzer()
        config = Signal(line_id="h", region=(0,0,1,1), direction="negative_to_positive")
        review = SignalReview([config])
        crossing = {"line_id":"h","direction":"negative_to_positive","approach_timestamp":.5,
                    "timestamp":.6,"frame":18,"track_id":5,"class":"car"}
        self.assertEqual(review.update(green, 0, [], safety), [])
        self.assertEqual(review.update(red, .1, [], safety), [])
        self.assertEqual(review.update(red, .3,[crossing | {"approach_timestamp":.05}],safety), [])
        self.assertEqual(review.update(unknown, .4,[crossing],safety), [])
        review.update(red,.45,[],safety)
        self.assertEqual(review.update(red,.6,[crossing],safety), [])
        self.assertEqual(review.update(red,.9,[crossing | {"approach_timestamp":.8}],safety)[0]["region"], "h")
        permitted = SignalReview([config.model_copy(update={"permitted_turn":True})])
        permitted.update(red,0,[],safety)
        self.assertEqual(permitted.update(red,.7,[crossing],safety), [])

    def test_calibration_validation_projection_and_speed(self):
        points = [(0,0),(1,0),(1,1),(0,1)]
        ground = [(0,0),(10,0),(10,10),(0,10)]
        with self.assertRaises(ValidationError):
            CalibrationSettings(image_points=[(0,0)]*4, ground_points_m=ground)
        model = CalibrationSettings(image_points=points, ground_points_m=ground)
        calibration = Calibration(model,101,101)
        np.testing.assert_allclose(calibration.project((50,50)),[5,5])
        self.assertIsNone(calibration.project((120,50)))
        traffic = TrafficAnalytics(calibration=calibration)
        for step in range(10):
            traffic.update_frame(step+1,boxes((1,2,10+4*step,50,.9)),NAMES,timestamp=step*.1)
        self.assertEqual(traffic.tracks[1].speed,14.4)

    def test_invalid_configuration(self):
        with self.assertRaises(ValidationError):
            AnalysisSettings(lines=[HORIZONTAL, HORIZONTAL])
        with self.assertRaises(ValidationError):
            AnalysisSettings(roi=[(0,0),(1,1),(1,0),(0,1)])


class MockInference:
    device = "cpu"

    def __init__(self, config, model_path=None, fps=30):
        self.frame = 0

    def update(self, frame, *, valid=True):
        self.frame += 1
        if not valid:
            return None, NAMES
        return boxes((1,2,min(100, 20 + 15*self.frame),70,.9),(2,0,60,72,.95)), NAMES


class TrackerTests(unittest.TestCase):
    def test_real_tracker_association_and_job_local_ids(self):
        from ultralytics.engine.results import Boxes

        def prediction(frame, **kwargs):
            x = int(frame[0, 0, 0])
            detection = np.asarray([[x, 20, x + 30, 60, .95, 2]], dtype=np.float32)
            return [SimpleNamespace(boxes=Boxes(detection, frame.shape[:2]))]

        detector = SimpleNamespace(predict=prediction, names=NAMES)
        with patch("ultralytics.YOLO", return_value=detector) as load, patch.object(Inference, "models", {}):
            for tracker in ("bytetrack", "botsort"):
                with self.subTest(tracker=tracker):
                    config = AnalysisSettings(tracker=tracker)
                    first = Inference(config)
                    frame = image()
                    frame[0, 0, 0] = 25
                    self.assertEqual(first.update(frame)[0].id, [1])
                    concurrent = Inference(config)
                    frame[0, 0, 0] = 85
                    self.assertEqual(concurrent.update(frame)[0].id, [1])
                    self.assertEqual(first.update(frame, valid=False)[0].id, [])
                    frame[0, 0, 0] = 30
                    self.assertEqual(first.update(frame)[0].id, [1])
                    self.assertIs(first.model, concurrent.model)
            self.assertEqual(load.call_count, 1)


def fixture(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160,120))
    if not writer.isOpened():
        raise RuntimeError("MP4 test encoder unavailable.")
    try:
        for _ in range(7):
            writer.write(image())
        writer.write(np.zeros_like(image()))
    finally:
        writer.release()


class IntegrationTests(unittest.TestCase):
    def test_queued_cancellation_completes_without_waiting_for_worker(self):
        from backend.api import main

        with TemporaryDirectory() as temporary, ThreadPoolExecutor(max_workers=1) as workers:
            root = Path(temporary)
            release = Event()
            workers.submit(release.wait)
            try:
                with patch.multiple(main,DB=root/"jobs.db",UPLOADS=root,OUTPUTS=root,JOBS={},WORKERS=workers):
                    main.db_init()
                    response = asyncio.run(main.create_job(UploadFile(io.BytesIO(b"queued"),filename="queued.mp4"),None))
                    outcome = main.cancel_job(response["id"])
                    self.assertEqual(outcome["status"],"cancelled")
                    self.assertIsNotNone(outcome["completed_at"])
                    self.assertEqual(main.get_job(response["id"]),outcome)
                    self.assertEqual(list(root.glob("*.mp4")),[])
            finally:
                release.set()

    def test_pipeline_csv_preview_evidence_and_cancellation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/"source.mp4"
            fixture(source)
            config = AnalysisSettings(lines=[
                VERTICAL.model_copy(update={"name":"  =SUM(1,2)"}),
                CountingLine(id="other",name="Other lane",start=(.36,0),end=(.36,1),
                             positive_to_negative_name="Toward town"),
            ])
            summary, events, total = analyze_video(source,root,"fixture",config,inference_factory=MockInference)
            self.assertEqual(summary["frames_processed"],8)
            self.assertEqual(total,8)
            self.assertEqual(summary["last_valid_frame"],7)
            self.assertEqual(summary["unique_vehicles"],1)
            self.assertEqual(summary["total_line_crossings"],2)
            self.assertEqual(summary["unique_crossing_vehicles"],1)
            self.assertEqual(summary["safety_warnings"],1)
            self.assertEqual(summary["invalid_frames"],1)
            self.assertEqual(summary["informational_events"],0)
            self.assertTrue((root/"preview.jpg").is_file())
            evidence = [row["evidence_path"] for row in events if row["severity"] == "WARNING"]
            self.assertTrue((root/evidence[0]).is_file())
            self.assertEqual({path.name for path in root.glob("*.csv")},
                             {"traffic_summary.csv","vehicle_details.csv","safety_alerts.csv"})
            with (root/"traffic_summary.csv").open(encoding="utf-8-sig",newline="") as stream:
                totals, = csv.DictReader(stream)
            self.assertEqual(totals["video_filename"],"source.mp4")
            self.assertEqual(totals["total_vehicles_detected"],"1")
            self.assertEqual(totals["vehicles_crossing_counting_lines"],"1")
            with (root/"vehicle_details.csv").open(encoding="utf-8-sig",newline="") as stream:
                track, = csv.DictReader(stream)
            self.assertEqual((track["tracking_id"],track["vehicle_type"]),("1","car"))
            self.assertEqual(set(track["counting_line_names"].splitlines()), {"'  =SUM(1,2)", "Other lane"})
            self.assertIn("Toward town", track["crossing_directions"].splitlines())
            self.assertEqual(len(track["crossing_timestamps_seconds"].splitlines()),2)
            with (root/"safety_alerts.csv").open(encoding="utf-8-sig",newline="") as stream:
                alert, = csv.DictReader(stream)
            self.assertEqual(alert["title"],"Road users too close")
            cap = cv2.VideoCapture(str(root/"annotated.mp4"))
            try:
                self.assertTrue(cap.isOpened())
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),8)
                self.assertIn(int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4,"little"),{b"avc1",b"h264"})
            finally:
                cap.release()
            with self.assertRaises(Cancelled):
                analyze_video(source,root,"cancel",config,cancelled=lambda: True,inference_factory=MockInference)

    def test_api_schema_and_legacy_database_migration(self):
        from backend.api import main

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/"source.mp4"
            fixture(source)
            db = root/"history.sqlite3"
            uploads, outputs = root/"uploads", root/"outputs"
            uploads.mkdir()
            outputs.mkdir()
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.execute("""CREATE TABLE jobs (id TEXT PRIMARY KEY, filename TEXT, status TEXT,
                    created_at TEXT, completed_at TEXT, summary_json TEXT, error TEXT)""")
                connection.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)",
                                   ("aaaaaaaaaaaa","old.mp4","completed","2025-01-01",None,'{"total_line_crossings":4}',None))
            def mocked(*args, **kwargs):
                return analyze_video(*args, **kwargs, inference_factory=MockInference)

            archived_safety = outputs/"aaaaaaaaaaaa_safety_events.csv"
            archived_safety.write_text("event_type,severity\nZONE_ENTRY_INFO,INFO\n"
                                       "PERSISTENT_PROXIMITY_REVIEW,WARNING\n",encoding="utf-8")
            with patch.multiple(main,DB=db,UPLOADS=uploads,OUTPUTS=outputs,JOBS={},analyze_video=mocked):
                main.db_init()
                legacy = main.get_job("aaaaaaaaaaaa")
                self.assertEqual(legacy["metrics"]["total_line_crossings"],4)
                self.assertEqual(len(main.safety_events("aaaaaaaaaaaa",0,30,True)["events"]),1)
                self.assertTrue(archived_safety.is_file())
                with self.assertRaises(HTTPException) as invalid:
                    asyncio.run(main.create_job(UploadFile(io.BytesIO(b"broken"),filename="bad.txt"),None))
                self.assertEqual(invalid.exception.status_code,400)
                state = asyncio.run(main.create_job(UploadFile(io.BytesIO(source.read_bytes()),filename="source.mp4"),None))
                deadline = monotonic() + 10
                while monotonic() < deadline:
                    state = main.get_job(state["id"])
                    if state["completed_at"]:
                        break
                    sleep(.03)
                self.assertEqual(state["status"],"completed",state["error"])
                self.assertEqual(state["metrics"],state["summary"])
                self.assertEqual(state["settings"]["model"],"yolo11n")
                self.assertEqual(state["frame"],8)
                self.assertEqual(main.list_jobs()[0]["id"],state["id"])
                for kind in ("traffic_summary","vehicle_details","safety_alerts","video"):
                    self.assertTrue(Path(main.download_report(state["id"],kind).path).is_file())
                with self.assertRaises(HTTPException) as absent:
                    main.download_report(state["id"],"classification")
                self.assertEqual(absent.exception.status_code,404)
                self.assertEqual(main.playback(state["id"]).media_type,"video/mp4")
                self.assertTrue(Path(main.final_preview(state["id"]).path).is_file())
                self.assertEqual(list(uploads.iterdir()),[])


if __name__ == "__main__":
    unittest.main()
