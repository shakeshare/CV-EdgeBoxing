# CV-EdgeBoxing
Collaborative computer vision project for machine-learning-based image edge detection and bounding-box annotation.

## From-scratch PyTorch detector

This repository includes a compact, educational object-detection pipeline implemented with PyTorch tensors and autograd. It initializes all weights randomly and does not use Ultralytics, pretrained weights, or the FathomNet dataset itself. The anchor-free detector predicts up to three objects per grid cell using independent prediction slots. If a cell contains more labeled object centers than slots, training reports an explicit error instead of silently discarding annotations.

Install the small runtime dependencies:

```bash
python -m pip install -r requirements.txt
```

Provide a YOLO-format `data.yaml` that points to your local exported dataset. For a train/test export, image directories conventionally use `images/train` and `images/test`; matching label directories are inferred as `labels/train` and `labels/test`. Each label text file has one normalized `class_id x_center y_center width height` row per object. Class names may be a YAML list or integer-keyed mapping:

```yaml
path: /path/to/fathomnet-export
train: images/train
test: images/test
names: [species_a, species_b]
```

With only `train` and `test`, every training image is used for training and the test set is evaluated once after training; no validation split is created. If a separate `val` directory is explicitly present, it is used for validation and checkpoint selection, and test remains reserved for the final evaluation.

Train from the repository root; the default device is CUDA when available, otherwise CPU:

```bash
python -m edgeboxing.train --data /path/to/data.yaml --epochs 20 --batch-size 8 --image-size 256
```

Checkpoints are saved under `runs/edgeboxing` by default (`last.pt`, and `best.pt` when a validation split is supplied). Run inference on a single image; a separate annotated PNG is saved beside the input by default:

```bash
python -m edgeboxing.predict --checkpoint runs/edgeboxing/last.pt --image /path/to/image.jpg
```

The output is `/path/to/image_detections.png`. Set `--output /path/to/result.png` to choose another location. The original image is never overwritten; each detection is drawn as a box with its class name and confidence score.

The detector remains a small single-scale educational model. A higher slot capacity fixes annotation overwrites for up to three same-cell objects, but does not guarantee better performance on the real dataset. No FathomNet data was available here, so no real-world recognition-rate improvement has been measured.

Preprocessing still resizes images directly to a square, which can distort object shape; changing that safely requires coordinated label and inference coordinate transforms and is outside this focused assignment fix. Inference retains configurable confidence and IoU thresholds (`--confidence` and `--iou`).

Dataset exports and generated checkpoints are local inputs/artifacts and must not be committed to the repository.

Run the focused synthetic-data tests with:

```bash
python -m pytest -q
```
