# Optional detector fine-tuning

Use COCO-pretrained YOLO11 weights as the baseline. Potential traffic-domain data includes UA-DETRAC, BDD100K, and relevant AI City Challenge releases. Review their use, access and redistribution terms before acquisition. Use appropriately licensed and consented footage for local Pakistani traffic, with representative camera heights, weather, time of day, traffic mixes and occlusion.

Train new categories such as rickshaw and Qingqi with agreed labeling guidelines and enough annotated examples. Define when they are distinct and when annotators should mark an example uncertain. Changing a COCO label leaves the checkpoint's learned categories unchanged. Preserve road users that the deployed dashboard still needs, such as pedestrians and cyclists. A learned custom checkpoint will also need a deployment class-map update because the dashboard accepts the built-in COCO labels.

## Dataset format

Group video frames by source clip and preferably by camera before assigning splits. Keep adjacent frames from a source clip in one split. Train on `train`, tune settings on `val`, and use an untouched `test` split for final evaluation. Include labeled hard cases, representative low-light examples and negative frames. A YOLO detection label row contains a zero-based class ID and normalized `center_x center_y width height`. Keep a matching text file for each labeled image. Review the labels visually before training.

```text
dataset/
  data.yaml
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

Example class map for a future local dataset. All IDs in the labels must match this order.

```yaml
path: C:/datasets/local_road
train: images/train
val: images/val
test: images/test
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: truck
  6: rickshaw
  7: qingqi
```

## Run locally

No dataset download or training runs during installation or analysis. The script requires an existing YAML file and uses the network only if Ultralytics needs the selected official starting checkpoint.

```powershell
python -m backend.scripts.train_detector "C:\datasets\local_road\data.yaml" --weights yolo11s.pt --epochs 40 --device 0
```

Set `--device cpu` for a small pipeline check. Use the exported weights on the held-out split only after tuning is complete. For tracking and traffic metrics, validate on contiguous footage with labeled track IDs and lane-specific crossings in addition to labeled detector images. See the [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect/).
