# CV-EdgeBoxing
Collaborative computer vision project for machine-learning-based image edge detection and bounding-box annotation.

## From-scratch PyTorch detector

This repository includes a compact, educational object-detection pipeline implemented with PyTorch tensors and autograd. It initializes all weights randomly and does not use Ultralytics, pretrained weights, or the FathomNet dataset itself. The anchor-free detector predicts up to four objects per grid cell using independent prediction slots. If a cell contains more labeled object centers than slots, training reports an explicit error instead of silently discarding annotations.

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

The trainer atomically replaces `last.pt` after each completed epoch and stores model weights, optimizer state, epoch, class names, image size, slot count, and best validation loss. Resume to a total of 20 epochs with:

```bash
python -m edgeboxing.train --data /path/to/data.yaml --output runs/edgeboxing --epochs 20 --resume runs/edgeboxing/last.pt
```

The `--epochs` value is the total target epoch, so a checkpoint at epoch 8 continues with epoch 9. Older checkpoints without optimizer state remain loadable; resume emits a warning and initializes a fresh optimizer state. Train/test-only behavior is unchanged: test data is evaluated only after training completes.

The detector remains a small single-scale educational model. A higher slot capacity fixes annotation overwrites for up to four same-cell objects, but does not guarantee better performance on the real dataset. No real-world recognition-rate improvement is claimed without an evaluation on the actual dataset.

Preprocessing still resizes images directly to a square, which can distort object shape; changing that safely requires coordinated label and inference coordinate transforms and is outside this focused assignment fix. Inference retains configurable confidence and IoU thresholds (`--confidence` and `--iou`).

Dataset exports and generated checkpoints are local inputs/artifacts and must not be committed to the repository.

## QMUL-OpenLogo Ultralytics pipeline

Install the runtime dependencies, including Ultralytics `>=8.4.50,<9` (the trainer uses
`cls_pw`, which is not supported by earlier 8.x releases):

```bash
python -m pip install -r requirements.txt
```

From the repository root, download and verify the official dataset. The downloader and trainer
default to the same `QMUL-OpenLogo` directory; when using a custom destination, pass it to both:

```bash
python QMUL-OpenLogo/download_qmul_openlogo.py
# Or: python QMUL-OpenLogo/download_qmul_openlogo.py --output /data/QMUL-OpenLogo
python QMUL-OpenLogo/train_openlogo.py --prepare-only
# For a custom destination, add: --data-root /data/QMUL-OpenLogo
```

Training prepares only the official train and validation annotations. Class IDs come exclusively
from usable training boxes; an unseen validation or test class is an error. Test annotations are
not read or converted during preparation or ordinary training/resume. Validation runs every epoch
by default to select the best checkpoint (`--no-val` disables it). To evaluate the held-out test
set as a final, explicit step, opt in with `--eval-test`; the evaluation uses the saved training
image size, batch size, worker count, and device unless `--device` is explicitly supplied:

```bash
python QMUL-OpenLogo/train_openlogo.py --epochs 150 --eval-test
python QMUL-OpenLogo/train_openlogo.py --resume --name logo_2h --eval-test
```

On `--resume`, the checkpoint supplies the training settings. Pass `--patience` or `--time` only when
the limit must change; supplied values override the checkpoint, and omitted flags keep its values. A
wall-clock limit is counted from the start of the current invocation, so pass the remaining budget to
enforce a total limit across a stop and resume.

`--aug logo` (the default) keeps augmentation geometric because logos are rigid in shape, colour and
lettering. When validation mAP stops tracking the training split, fine-tune the checkpoint with
`--aug logo_regularized` instead of adding epochs; it widens the scale jitter, adds light mixup, and
is meant for a short warm-started run. `--weight-decay` (default 0.0005) is the other lever: raise it
when the training split scores far above validation.

Ultralytics scores checkpoints with mAP50-95 only, so `best.pt` tracks localisation quality. Pass
`--best-metric mAP50` to score `best.pt` and the early-stopping counter by mAP50 instead:

```bash
python QMUL-OpenLogo/train_openlogo.py --weights QMUL-OpenLogo/runs/logo_2h/weights/best.pt \
    --name logo_ft --aug logo_regularized --mosaic 0.6 --close-mosaic 3 --lr0 0.0005 --epochs 30 \
    --patience 5 --weight-decay 0.005 --best-metric mAP50
```

Use the same `--data-root /data/QMUL-OpenLogo` option on the trainer when the downloader used a
custom `--output`. Prepared YOLO files are safely regenerated in the derived `dataset_yolo`
directory; the downloaded source images and annotations are left untouched.

Run the focused synthetic-data tests with:

```bash
python -m pytest -q
```
