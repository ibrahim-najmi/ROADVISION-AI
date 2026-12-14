from pathlib import Path
from ultralytics import YOLO

class RoadVisionDetector:
    def __init__(self, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)

    def detect_image(self, image_path, confidence=0.35):
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return self.model.predict(source=str(path), conf=confidence, verbose=False)[0]

    def summarize(self, result):
        items = []
        if result.boxes is None:
            return items
        for box in result.boxes:
            cid = int(box.cls.item())
            items.append({"class": result.names[cid],
                          "confidence": round(float(box.conf.item()), 3),
                          "box_xyxy": [round(float(v), 1) for v in box.xyxy[0].tolist()]})
        return items
