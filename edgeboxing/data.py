from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset


def _class_names(value):
    if isinstance(value, list):
        return [str(name) for name in value]
    if isinstance(value, dict):
        return [str(value[key]) for key in sorted(value, key=lambda key: int(key))]
    raise ValueError("data.yaml must define class names as a list or integer-keyed mapping")


def load_data_config(config_path):
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping")

    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = config_path.parent / root
    names = _class_names(config.get("names"))
    if not names:
        raise ValueError("data.yaml must define at least one class name")

    splits = {}
    if not config.get("train"):
        raise ValueError("data.yaml is missing the 'train' image directory")
    for split in ("train", "val", "test"):
        value = config.get(split)
        if not value:
            continue
        image_dir = Path(value)
        splits[split] = image_dir if image_dir.is_absolute() else root / image_dir
    return names, splits


def _labels_dir(image_dir):
    parts = list(image_dir.parts)
    for index, part in enumerate(parts):
        if part.lower() == "images":
            parts[index] = "labels"
            return Path(*parts)
    return image_dir.parent / "labels" / image_dir.name


def _image_tensor(image, image_size):
    image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return tensor.reshape(image_size, image_size, 3).permute(2, 0, 1).float().div_(255.0)


class YoloDetectionDataset(Dataset):
    """Load images and normalized ``class x_center y_center width height`` labels."""

    def __init__(self, image_dir, class_names, image_size=256):
        self.image_dir = Path(image_dir)
        self.label_dir = _labels_dir(self.image_dir)
        self.class_names = list(class_names)
        self.image_size = int(image_size)
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        self.images = sorted(
            path for path in self.image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if not self.images:
            raise ValueError(f"No supported images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def _read_labels(self, image_path):
        relative = image_path.relative_to(self.image_dir).with_suffix(".txt")
        label_path = self.label_dir / relative
        if not label_path.exists():
            return torch.zeros((0, 5), dtype=torch.float32)

        rows = []
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            values = line.split()
            if len(values) != 5:
                raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO values")
            try:
                class_id = int(values[0])
                x_center, y_center, width, height = map(float, values[1:])
            except ValueError as error:
                raise ValueError(f"{label_path}:{line_number}: invalid YOLO values") from error
            if not 0 <= class_id < len(self.class_names):
                raise ValueError(f"{label_path}:{line_number}: class id {class_id} is out of range")
            if not all(0.0 <= value <= 1.0 for value in (x_center, y_center, width, height)):
                raise ValueError(f"{label_path}:{line_number}: box values must be normalized to [0, 1]")
            if width <= 0.0 or height <= 0.0:
                raise ValueError(f"{label_path}:{line_number}: box width and height must be positive")
            rows.append([class_id, x_center, y_center, width, height])
        return torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)

    def __getitem__(self, index):
        image_path = self.images[index]
        with Image.open(image_path) as image:
            image = _image_tensor(image, self.image_size)
        return image, self._read_labels(image_path)


def detection_collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)
