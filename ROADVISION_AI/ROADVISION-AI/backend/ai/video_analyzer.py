import csv
from pathlib import Path
import cv2
from ultralytics import YOLO
from backend.ai.traffic_analytics import TrafficAnalytics
from backend.ai.safety_analyzer import SafetyAnalyzer

class RoadVideoAnalyzer:
    ROAD_CLASSES=[0,1,2,3,5,7]

    def __init__(self, model_path="yolo11n.pt", confidence=0.35):
        self.model=YOLO(model_path)
        self.confidence=confidence

    def analyze_video(self, video_path, output_path, events_path, summary_path,
                      line_ratio, safety_path, zone, expected_direction,
                      proximity_pixels, wrong_way_min_pixels, proximity_min_frames=5):
        source=Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f"Video not found: {source}")
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {source}")
        fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width<=0 or height<=0:
            cap.release()
            raise RuntimeError("Invalid video dimensions.")
        line_y=int(height*line_ratio)
        traffic=TrafficAnalytics(line_y)
        safety=SafetyAnalyzer(zone,expected_direction,proximity_pixels,proximity_min_frames,wrong_way_min_pixels)
        out=Path(output_path); events_file=Path(events_path); summary_file=Path(summary_path); safety_file=Path(safety_path)
        for p in (out,events_file,summary_file,safety_file): p.parent.mkdir(parents=True,exist_ok=True)
        writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot create output video: {out}")
        frame_no=0
        try:
            while True:
                ok,frame=cap.read()
                if not ok: break
                frame_no+=1
                result=self.model.track(source=frame,persist=True,tracker="bytetrack.yaml",
                    conf=self.confidence,classes=self.ROAD_CLASSES,verbose=False)[0]
                _,n,density=traffic.update_frame(frame_no,result.boxes,result.names)
                safety_now=safety.update(frame_no,result.boxes,result.names,width,height)
                annotated=result.plot()
                cv2.line(annotated,(0,line_y),(width-1,line_y),(0,255,255),2)
                l,t,r,b=zone
                cv2.rectangle(annotated,(int(l*width),int(t*height)),
                    (int(r*width),int(b*height)),(0,165,255),2)
                cv2.putText(annotated,f"Objects: {n} | Density: {density} | Crossings: {len(traffic.events)}",
                    (12,28),cv2.FONT_HERSHEY_SIMPLEX,0.58,(255,255,255),2,cv2.LINE_AA)
                cv2.putText(annotated,f"Safety review events this frame: {len(safety_now)}",
                    (12,54),cv2.FONT_HERSHEY_SIMPLEX,0.58,(0,200,255),2,cv2.LINE_AA)
                writer.write(annotated)
                if frame_no%30==0:
                    print(f"Processed {frame_no} frames | crossings={len(traffic.events)} | safety events={len(safety.events)}")
        finally:
            cap.release(); writer.release()
        with events_file.open("w",newline="",encoding="utf-8") as f:
            fields=["frame","track_id","class","direction","center_x","center_y"]
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(traffic.events)
        report=traffic.summary()
        with summary_file.open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["metric","value"])
            for k,v in report.items():
                if isinstance(v,dict):
                    for sub,val in v.items(): w.writerow([f"{k}_{sub}",val])
                else: w.writerow([k,v])
        with safety_file.open("w",newline="",encoding="utf-8") as f:
            fields=["frame","event_type","track_id_or_pair","class","severity","confidence","details"]
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(safety.events)
        return report,safety.events,out.resolve(),events_file.resolve(),summary_file.resolve(),safety_file.resolve(),line_y
