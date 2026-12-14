import argparse
from backend.ai.video_analyzer import RoadVideoAnalyzer

def main():
    p=argparse.ArgumentParser(description="ROADVISION AI traffic and experimental safety analysis")
    p.add_argument("video")
    p.add_argument("--conf",type=float,default=0.35)
    p.add_argument("--line-ratio",type=float,default=0.55)
    p.add_argument("--out",default="output/tracked_video.mp4")
    p.add_argument("--events",default="output/traffic_events.csv")
    p.add_argument("--summary",default="output/traffic_summary.csv")
    p.add_argument("--safety-events",default="output/safety_events.csv")
    p.add_argument("--zone",nargs=4,type=float,default=[0.25,0.35,0.75,0.95],
                   metavar=("LEFT","TOP","RIGHT","BOTTOM"))
    p.add_argument("--expected-direction",choices=["up","down"],default=None,
                   help="Camera-specific expected vertical direction; disabled by default.")
    p.add_argument("--proximity-pixels",type=float,default=70)
    p.add_argument("--proximity-min-frames",type=int,default=5,
                   help="Consecutive frames required before a proximity review event.")
    p.add_argument("--wrong-way-min-pixels",type=float,default=35)
    a=p.parse_args()
    if not 0.05<=a.line_ratio<=0.95: p.error("--line-ratio must be 0.05–0.95")
    if a.proximity_pixels <= 0: p.error("--proximity-pixels must be positive")
    if a.proximity_min_frames < 2: p.error("--proximity-min-frames must be at least 2")
    analyzer=RoadVideoAnalyzer(confidence=a.conf)
    report,safety,video,events,summary,safety_csv,line_y=analyzer.analyze_video(
        a.video,a.out,a.events,a.summary,a.line_ratio,a.safety_events,
        tuple(a.zone),a.expected_direction,a.proximity_pixels,a.wrong_way_min_pixels,
        a.proximity_min_frames)
    print("\n========== ROADVISION AI REPORT ==========")
    print("Frames:",report["frames_processed"])
    print("Line crossings:",report["total_line_crossings"])
    print("Crossings by class:",report["crossings_by_class"])
    print("Density (% frames):",report["density_frame_percentages"])
    print("Safety events:",len(safety))
    print("Video:",video)
    print("Traffic events:",events)
    print("Traffic summary:",summary)
    print("Safety events CSV:",safety_csv)
    print("NOTE: zone entries are INFO only; proximity/direction are LOW-confidence review prompts, not collision predictions.")

if __name__=="__main__":
    main()
