from pathlib import Path

import torch
from PIL import Image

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
    """Decode ``[B, H, W, 5 + classes]`` model output into normalized xyxy detections."""
    batch, grid_h, grid_w, _ = predictions.shape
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
            ((cols + image_predictions[..., 1].sigmoid()) / grid_w,
             (rows + image_predictions[..., 2].sigmoid()) / grid_h),
            dim=-1,
        )
        sizes = image_predictions[..., 3:5].sigmoid()
        boxes = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1).clamp(0, 1)
        selected = scores >= confidence_threshold
        boxes, scores, class_ids = boxes[selected], scores[selected], class_ids[selected]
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
    model = TinyDetector(checkpoint["num_classes"]).to(device)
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
