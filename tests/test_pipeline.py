import torch
from PIL import Image

from edgeboxing.data import YoloDetectionDataset, detection_collate, load_data_config
from edgeboxing.inference import decode_predictions, nms
from edgeboxing.loss import DetectionLoss
from edgeboxing.model import TinyDetector


def test_yolo_dataset_and_config(tmp_path):
    image_dir = tmp_path / "images" / "train"
    label_dir = tmp_path / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    Image.new("RGB", (20, 12), color=(25, 100, 200)).save(image_dir / "sample.png")
    (label_dir / "sample.txt").write_text("1 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        "path: .\ntrain: images/train\ntest: images/train\nnames: [fish, crab]\n",
        encoding="utf-8",
    )

    names, splits = load_data_config(config_path)
    dataset = YoloDetectionDataset(splits["train"], names, image_size=32)
    image, targets = dataset[0]
    assert names == ["fish", "crab"]
    assert "val" not in splits
    assert splits["test"] == splits["train"]
    assert image.shape == (3, 32, 32)
    assert torch.allclose(targets[0], torch.tensor([1.0, 0.5, 0.5, 0.2, 0.4]))
    batch_images, batch_targets = detection_collate([dataset[0]])
    assert batch_images.shape == (1, 3, 32, 32)
    assert len(batch_targets) == 1


def test_detector_loss_backprop_and_decode():
    model = TinyDetector(num_classes=2)
    images = torch.rand(2, 3, 64, 64)
    predictions = model(images)
    targets = [
        torch.tensor([[0.0, 0.25, 0.5, 0.2, 0.3]]),
        torch.zeros((0, 5)),
    ]
    losses = DetectionLoss()(predictions, targets)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert model.network[-1].weight.grad is not None
    decoded = decode_predictions(predictions.detach(), confidence_threshold=0.0)
    assert len(decoded) == 2
    assert decoded[0].ndim == 2 and decoded[0].shape[1] == 6


def test_nms_suppresses_overlapping_boxes():
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.05, 0.05, 0.95, 0.95]])
    keep = nms(boxes, torch.tensor([0.9, 0.8]), iou_threshold=0.5)
    assert keep.tolist() == [0]
