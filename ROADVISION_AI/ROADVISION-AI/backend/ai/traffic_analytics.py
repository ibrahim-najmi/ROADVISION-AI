from collections import Counter

class TrafficAnalytics:
    """Counts vehicle crossings only; density includes all detected road users."""
    LOW_MAX, MEDIUM_MAX = 5, 15
    VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}

    def __init__(self, line_y):
        self.line_y = int(line_y)
        self.previous = {}
        self.counted = set()
        self.crossings = Counter()
        self.events = []
        self.frame_counts = []
        self.densities = Counter()

    @staticmethod
    def density_label(n):
        return "Low" if n <= 5 else "Medium" if n <= 15 else "High"

    def update_frame(self, frame, boxes, names):
        n = len(boxes) if boxes is not None else 0
        density = self.density_label(n)
        self.frame_counts.append(n)
        self.densities[density] += 1
        new_events = []
        if boxes is None or boxes.id is None:
            return new_events, n, density
        coords = boxes.xyxy.cpu().tolist()
        ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        for tid, cid, xyxy in zip(ids, classes, coords):
            x1,y1,x2,y2 = xyxy
            cx,cy = (x1+x2)/2, (y1+y2)/2
            tid, label = int(tid), names[int(cid)]
            prev = self.previous.get(tid)
            self.previous[tid] = (cx,cy)
            # Pedestrians remain detected/tracked and contribute to density,
            # but are not included in vehicle traffic crossing statistics.
            if label not in self.VEHICLE_CLASSES or prev is None or tid in self.counted:
                continue
            direction = "down" if prev[1] < self.line_y <= cy else "up" if prev[1] > self.line_y >= cy else None
            if direction:
                self.counted.add(tid)
                self.crossings[(label,direction)] += 1
                event = {"frame":frame,"track_id":tid,"class":label,"direction":direction,
                         "center_x":round(cx,1),"center_y":round(cy,1)}
                self.events.append(event)
                new_events.append(event)
        return new_events,n,density

    def summary(self):
        total=len(self.frame_counts)
        by_class,by_dir=Counter(),Counter()
        for (label,direction),count in self.crossings.items():
            by_class[label]+=count; by_dir[direction]+=count
        return {"frames_processed":total,
            "average_objects_per_frame":round(sum(self.frame_counts)/total,2) if total else 0,
            "maximum_objects_in_one_frame":max(self.frame_counts,default=0),
            "total_line_crossings":len(self.events),
            "crossings_by_class":dict(by_class),"crossings_by_direction":dict(by_dir),
            "density_frame_percentages":{k:round(self.densities[k]/total*100,2) if total else 0 for k in ("Low","Medium","High")}}
