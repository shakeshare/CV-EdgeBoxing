import argparse
import os
import tempfile
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import YoloDetectionDataset, detection_collate, load_data_config
from .loss import DetectionLoss
from .model import DEFAULT_NUM_SLOTS, TinyDetector


def save_checkpoint_atomic(path, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def restore_training_checkpoint(checkpoint, model, optimizer, class_names, image_size):
    expected = {
        "num_classes": model.num_classes,
        "num_slots": model.num_slots,
        "class_names": list(class_names),
        "image_size": image_size,
    }
    for key, value in expected.items():
        checkpoint_value = checkpoint.get(key, 1 if key == "num_slots" else None)
        if checkpoint_value != value:
            raise ValueError(
                f"Resume checkpoint {key} mismatch: expected {value!r}, "
                f"found {checkpoint_value!r}"
            )

    model.load_state_dict(checkpoint["model"])
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        warnings.warn(
            "Resume checkpoint has no optimizer state; optimizer will restart from its initial state.",
            RuntimeWarning,
            stacklevel=2,
        )
    return int(checkpoint.get("epoch", 0)), float(
        checkpoint.get("best_val_loss", float("inf"))
    )


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "objectness": 0.0, "box": 0.0, "class": 0.0}
    sample_count = 0
    for images, targets in loader:
        images = images.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            components = criterion(model(images), targets)
            if training:
                components["loss"].backward()
                optimizer.step()
        count = images.shape[0]
        sample_count += count
        for key in totals:
            totals[key] += float(components[key].detach()) * count
    return {key: value / max(sample_count, 1) for key, value in totals.items()}


def train(data_yaml, output_dir, epochs=20, batch_size=8, image_size=256,
          learning_rate=1e-3, workers=0, device=None, resume=None):
    class_names, splits = load_data_config(data_yaml)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    resume_checkpoint = None
    num_slots = DEFAULT_NUM_SLOTS
    if resume is not None:
        resume_checkpoint = torch.load(resume, map_location=device, weights_only=False)
        num_slots = resume_checkpoint.get("num_slots", 1)
    datasets = {
        "train": YoloDetectionDataset(splits["train"], class_names, image_size)
    }
    if "val" in splits:
        datasets["val"] = YoloDetectionDataset(splits["val"], class_names, image_size)
    if "test" in splits:
        datasets["test"] = YoloDetectionDataset(splits["test"], class_names, image_size)
    loaders = {
        split: DataLoader(
            dataset, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=workers, collate_fn=detection_collate,
        )
        for split, dataset in datasets.items()
    }
    model = TinyDetector(len(class_names), num_slots=num_slots).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = DetectionLoss()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_checkpoint = output_dir / "best.pt"
    last_checkpoint = output_dir / "last.pt"
    start_epoch = 1
    if resume_checkpoint is not None:
        completed_epoch, best_loss = restore_training_checkpoint(
            resume_checkpoint, model, optimizer, class_names, image_size
        )
        start_epoch = completed_epoch + 1
        if "val" in loaders and not best_checkpoint.exists():
            best_loss = float("inf")

    for epoch in range(start_epoch, epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer)
        is_best = False
        log = f"epoch {epoch}/{epochs} train_loss={train_metrics['loss']:.4f}"
        if "val" in loaders:
            val_metrics = run_epoch(model, loaders["val"], criterion, device)
            if val_metrics["loss"] < best_loss:
                best_loss = val_metrics["loss"]
                is_best = True
            log += f" val_loss={val_metrics['loss']:.4f}"
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_loss,
            "num_classes": len(class_names),
            "num_slots": model.num_slots,
            "class_names": class_names,
            "image_size": image_size,
        }
        save_checkpoint_atomic(last_checkpoint, checkpoint)
        if is_best:
            save_checkpoint_atomic(best_checkpoint, checkpoint)
        print(log)
    if "test" in loaders:
        if "val" in loaders and best_checkpoint.exists():
            checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
        test_metrics = run_epoch(model, loaders["test"], criterion, device)
        print(f"final test_loss={test_metrics['loss']:.4f}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train the from-scratch PyTorch detector")
    parser.add_argument("--data", required=True, help="Path to a YOLO data.yaml")
    parser.add_argument("--output", default="runs/edgeboxing")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available, otherwise CPU")
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from a training checkpoint (for example runs/edgeboxing/last.pt)",
    )
    args = parser.parse_args()
    train(
        args.data, args.output, args.epochs, args.batch_size, args.image_size,
        args.learning_rate, args.workers, args.device, args.resume,
    )


if __name__ == "__main__":
    main()
