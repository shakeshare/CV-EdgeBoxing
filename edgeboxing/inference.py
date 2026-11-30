from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from .data import _image_tensor
from .model import TinyDetector


def box_iou(box, boxes):
    top_left = torch.maximum(box[:2], boxes[:, :2])
    bottom_right = torch.minimum(box[2:], boxes[:, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=1)
    area_box = (box[2:] - box[:2]).clamp(min=0).prod()
    area_boxes = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(dim=1)
    return intersection / (area_box + area_boxes - intersection).clamp(min=1e-8)


def nms(boxes, scores, iou_threshold=0.45):
    """Greedy non-maximum suppression implemented with PyTorch operations."""
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        current = order[0]
        keep.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        order = remaining[box_iou(boxes[current], boxes[remaining]) <= iou_threshold]
    return torch.stack(keep) if keep else torch.empty(0, dtype=torch.long, device=boxes.device)


def decode_predictions(predictions, confidence_threshold=0.25, iou_threshold=0.45):
    """Decode ``[B, H, W, slots, 5 + classes]`` output to normalized xyxy boxes."""
    if predictions.ndim == 4:
        predictions = predictions.unsqueeze(-2)
    if predictions.ndim != 5:
        raise ValueError("predictions must have four or five dimensions")
    _, grid_h, grid_w, _, _ = predictions.shape
    results = []
    for image_predictions in predictions:
        objectness = image_predictions[..., 0].sigmoid()
        class_probabilities = image_predictions[..., 5:].softmax(dim=-1)
        class_scores, class_ids = class_probabilities.max(dim=-1)
        scores = objectness * class_scores

        rows, cols = torch.meshgrid(
            torch.arange(grid_h, device=predictions.device),
            torch.arange(grid_w, device=predictions.device),
            indexing="ij",
        )
        centers = torch.stack(
            ((cols[..., None] + image_predictions[..., 1].sigmoid()) / grid_w,
             (rows[..., None] + image_predictions[..., 2].sigmoid()) / grid_h),
            dim=-1,
        )
        sizes = image_predictions[..., 3:5].sigmoid()
        boxes = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1).clamp(0, 1)
        selected = scores.reshape(-1) >= confidence_threshold
        boxes = boxes.reshape(-1, 4)[selected]
        scores = scores.reshape(-1)[selected]
        class_ids = class_ids.reshape(-1)[selected]
        if not scores.numel():
            results.append(predictions.new_zeros((0, 6)))
            continue

        detections = []
        for class_id in class_ids.unique():
            class_mask = class_ids == class_id
            class_boxes, class_scores = boxes[class_mask], scores[class_mask]
            keep = nms(class_boxes, class_scores, iou_threshold)
            detections.append(torch.cat((
                class_boxes[keep],
                class_scores[keep, None],
                class_id.to(dtype=predictions.dtype).expand(keep.numel(), 1),
            ), dim=1))
        results.append(torch.cat(detections, dim=0))
    return results


def load_detector(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = TinyDetector(
        checkpoint["num_classes"], num_slots=checkpoint.get("num_slots", 1)
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint["class_names"], checkpoint["image_size"]


@torch.no_grad()
def predict_image(model, image_path, image_size, device="cpu",
                  confidence_threshold=0.25, iou_threshold=0.45):
    with Image.open(Path(image_path)) as image:
        tensor = _image_tensor(image, image_size).unsqueeze(0).to(device)
    return decode_predictions(
        model(tensor), confidence_threshold, iou_threshold
    )[0]


def save_detection_overlay(image_path, detections, class_names, output_path=None):
    """Draw normalized xyxy detections and save without modifying the source image."""
    image_path = Path(image_path)
    if output_path is None:
        output_path = image_path.with_name(f"{image_path.stem}_detections.png")
    else:
        output_path = Path(output_path)
    if image_path.resolve() == output_path.resolve():
        raise ValueError("Overlay output path must not overwrite the input image")

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width, height = image.size
    line_width = max(2, round(min(width, height) / 200))

    for x1, y1, x2, y2, score, class_id in detections.tolist():
        left = round(max(0.0, min(1.0, x1)) * (width - 1))
        top = round(max(0.0, min(1.0, y1)) * (height - 1))
        right = round(max(0.0, min(1.0, x2)) * (width - 1))
        bottom = round(max(0.0, min(1.0, y2)) * (height - 1))
        color = (255, 64, 32)
        draw.rectangle((left, top, right, bottom), outline=color, width=line_width)
        label = f"{class_names[int(class_id)]} {score:.2f}"
        text_bounds = draw.textbbox((0, 0), label, font=font)
        text_width = text_bounds[2] - text_bounds[0]
        text_height = text_bounds[3] - text_bounds[1]
        label_top = top if top >= text_height + 4 else min(height - text_height - 4, bottom)
        draw.rectangle(
            (left, label_top, min(width - 1, left + text_width + 6), label_top + text_height + 4),
            fill=color,
        )
        draw.text((left + 3, label_top + 2), label, fill=(255, 255, 255), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path
