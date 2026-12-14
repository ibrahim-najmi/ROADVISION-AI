import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a local YOLO-format road detection dataset.")
    parser.add_argument("dataset", type=Path, help="Existing dataset YAML with image splits and class names")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--image-size", type=int, choices=(640, 960), default=640)
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device index such as 0")
    parser.add_argument("--project", default="output/training")
    args = parser.parse_args()
    if not args.dataset.is_file() or args.dataset.suffix.lower() not in {".yaml", ".yml"}:
        parser.error("dataset must be an existing local YAML file")
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    from ultralytics import YOLO
    from ultralytics.utils import YAML

    definition = YAML.load(str(args.dataset.resolve()))
    if "download" in definition:
        parser.error("Remove the download entry and prepare the dataset locally before training.")

    YOLO(args.weights).train(data=str(args.dataset.resolve()), epochs=args.epochs,
                             imgsz=args.image_size, device=args.device, project=args.project)


if __name__ == "__main__":
    main()
