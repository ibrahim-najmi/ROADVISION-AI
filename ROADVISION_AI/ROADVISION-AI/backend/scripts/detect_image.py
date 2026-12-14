import argparse
from pathlib import Path
import cv2
from backend.ai.detector import RoadVisionDetector

def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--out", default="output/detected_image.jpg")
    a = p.parse_args()
    output = Path(a.out)
    if output.resolve() == Path(a.image).resolve():
        p.error("--out must differ from the input image")
    detector = RoadVisionDetector()
    result = detector.detect_image(a.image, a.conf)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), result.plot()):
        raise RuntimeError(f"Could not save image: {output}")
    print("Detections:", detector.summarize(result))
    print("Saved:", output.resolve())

if __name__ == "__main__":
    main()
