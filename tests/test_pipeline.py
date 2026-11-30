from contextlib import redirect_stdout
import io
import warnings

import torch
from PIL import Image

from edgeboxing.data import YoloDetectionDataset, detection_collate, load_data_config
from edgeboxing.inference import (
    decode_predictions,
    load_detector,
    nms,
    save_detection_overlay,
)
from edgeboxing.loss import DetectionLoss
from edgeboxing.model import TinyDetector
from edgeboxing.train import (
    restore_training_checkpoint,
    save_checkpoint_atomic,
    train as train_detector,
)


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
    assert predictions.shape[3] == model.num_slots == 4
    decoded = decode_predictions(predictions.detach(), confidence_threshold=0.0)
    assert len(decoded) == 2
    assert decoded[0].ndim == 2 and decoded[0].shape[1] == 6


def test_loss_assigns_multiple_objects_in_same_cell_to_distinct_slots():
    predictions = torch.zeros((1, 1, 1, 4, 7), requires_grad=True)
    targets = [torch.tensor([
        [0.0, 0.2, 0.2, 0.1, 0.1],
        [1.0, 0.4, 0.4, 0.2, 0.2],
    ])]

    losses = DetectionLoss()(predictions, targets)
    expected_boxes = torch.tensor([
        [0.2, 0.2, 0.1, 0.1],
        [0.4, 0.4, 0.2, 0.2],
    ])
    expected_box_loss = 0.5 * (expected_boxes - 0.5).square().mean()
    assert torch.allclose(losses["box"], expected_box_loss)
    losses["loss"].backward()
    assert predictions.grad is not None
    assert predictions.grad[0, 0, 0, :2].abs().sum() > 0


def test_loss_rejects_more_same_cell_objects_than_prediction_slots():
    predictions = torch.zeros((1, 1, 1, 4, 6))
    targets = [torch.tensor([
        [0.0, 0.2, 0.2, 0.1, 0.1],
        [0.0, 0.3, 0.3, 0.1, 0.1],
        [0.0, 0.4, 0.4, 0.1, 0.1],
        [0.0, 0.5, 0.5, 0.1, 0.1],
        [0.0, 0.6, 0.6, 0.1, 0.1],
    ])]
    try:
        DetectionLoss()(predictions, targets)
    except ValueError as error:
        assert "more than 4 objects" in str(error)
    else:
        raise AssertionError("Expected over-capacity cell assignment to fail")


def test_legacy_single_slot_checkpoint_still_loads(tmp_path):
    legacy_model = TinyDetector(num_classes=1, num_slots=1)
    checkpoint_path = tmp_path / "legacy.pt"
    torch.save({
        "model": legacy_model.state_dict(),
        "num_classes": 1,
        "class_names": ["fish"],
        "image_size": 32,
    }, checkpoint_path)

    model, class_names, image_size = load_detector(checkpoint_path)
    assert model.num_slots == 1
    assert class_names == ["fish"]
    assert image_size == 32
    assert model(torch.rand(1, 3, 32, 32)).shape[3] == 1


def test_training_checkpoint_saves_optimizer_and_restores_resume_state(tmp_path):
    model = TinyDetector(num_classes=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    predictions = model(torch.rand(1, 3, 32, 32))
    predictions.sum().backward()
    optimizer.step()
    checkpoint = {
        "epoch": 5,
        "model": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": 0.75,
        "num_classes": 1,
        "num_slots": model.num_slots,
        "class_names": ["fish"],
        "image_size": 32,
    }
    path = tmp_path / "nested" / "last.pt"
    save_checkpoint_atomic(path, checkpoint)

    restored_model = TinyDetector(num_classes=1, num_slots=model.num_slots)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.1)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    epoch, best_loss = restore_training_checkpoint(
        loaded, restored_model, restored_optimizer, ["fish"], 32
    )
    assert epoch == 5 and best_loss == 0.75
    assert len(restored_optimizer.state) == len(optimizer.state)
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored_model.state_dict()[key])
    assert list(path.parent.iterdir()) == [path]


def test_resume_without_optimizer_state_warns_and_resets_optimizer():
    model = TinyDetector(num_classes=1)
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = {
        "epoch": 2,
        "model": model.state_dict(),
        "num_classes": 1,
        "num_slots": model.num_slots,
        "class_names": ["fish"],
        "image_size": 32,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        epoch, _ = restore_training_checkpoint(
            checkpoint, model, optimizer, ["fish"], 32
        )
    assert epoch == 2
    assert len(optimizer.state) == 0
    assert len(caught) == 1
    assert "optimizer state" in str(caught[0].message)


def test_training_resumes_at_next_epoch_and_evaluates_test_afterward(tmp_path):
    for split in ("train", "test"):
        image_dir = tmp_path / "images" / split
        label_dir = tmp_path / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        Image.new("RGB", (24, 20), (40, 80, 120)).save(image_dir / "sample.png")
        (label_dir / "sample.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
    config = tmp_path / "data.yaml"
    config.write_text(
        "path: .\ntrain: images/train\ntest: images/test\nnames: [fish]\n",
        encoding="utf-8",
    )
    output = tmp_path / "checkpoints"

    training_output = io.StringIO()
    with redirect_stdout(training_output):
        train_detector(config, output, epochs=1, batch_size=1, image_size=32, device="cpu")
        first_checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        assert first_checkpoint["epoch"] == 1
        assert "optimizer_state_dict" in first_checkpoint
        train_detector(
            config, output, epochs=2, batch_size=1, image_size=32, device="cpu",
            resume=output / "last.pt",
        )
    resumed_checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
    assert resumed_checkpoint["epoch"] == 2
    assert resumed_checkpoint["num_slots"] == 4
    assert "epoch 2/2" in training_output.getvalue()
    assert "final test_loss=" in training_output.getvalue()


def test_nms_suppresses_overlapping_boxes():
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.05, 0.05, 0.95, 0.95]])
    keep = nms(boxes, torch.tensor([0.9, 0.8]), iou_threshold=0.5)
    assert keep.tolist() == [0]


def test_overlay_saves_annotated_copy_without_changing_source(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (80, 60), (0, 0, 0)).save(source)
    detections = torch.tensor([[0.2, 0.2, 0.8, 0.8, 0.93, 0.0]])
    output = save_detection_overlay(source, detections, ["fish"])

    assert output == tmp_path / "source_detections.png"
    assert source.exists()
    with Image.open(source) as original, Image.open(output) as annotated:
        assert original.size == annotated.size == (80, 60)
        assert original.getpixel((16, 20)) == (0, 0, 0)
        assert annotated.getpixel((16, 20)) != (0, 0, 0)


def test_overlay_rejects_output_that_would_overwrite_source(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (16, 16)).save(source)
    try:
        save_detection_overlay(source, torch.zeros((0, 6)), ["fish"], source)
    except ValueError as error:
        assert "overwrite" in str(error)
    else:
        raise AssertionError("Expected output path collision to be rejected")
