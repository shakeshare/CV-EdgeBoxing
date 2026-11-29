import torch
from torch import nn
from torch.nn import functional as F


class DetectionLoss(nn.Module):
    """Assign each object to its center cell and optimize box, class, and objectness."""

    def forward(self, predictions, targets):
        batch, grid_h, grid_w, _ = predictions.shape
        object_targets = predictions.new_zeros((batch, grid_h, grid_w))
        box_targets = predictions.new_zeros((batch, grid_h, grid_w, 4))
        class_targets = torch.zeros(
            (batch, grid_h, grid_w), dtype=torch.long, device=predictions.device
        )

        for batch_index, objects in enumerate(targets):
            objects = objects.to(device=predictions.device, dtype=predictions.dtype)
            for obj in objects:
                class_id, x_center, y_center, width, height = obj
                col = min(int(x_center.item() * grid_w), grid_w - 1)
                row = min(int(y_center.item() * grid_h), grid_h - 1)
                object_targets[batch_index, row, col] = 1.0
                box_targets[batch_index, row, col] = torch.stack(
                    (x_center * grid_w - col, y_center * grid_h - row, width, height)
                )
                class_targets[batch_index, row, col] = class_id.long()

        positive = object_targets.bool()
        objectness_loss = F.binary_cross_entropy_with_logits(
            predictions[..., 0], object_targets
        )
        if positive.any():
            predicted_boxes = predictions[..., 1:5].sigmoid()[positive]
            box_loss = F.smooth_l1_loss(predicted_boxes, box_targets[positive])
            class_loss = F.cross_entropy(predictions[..., 5:][positive], class_targets[positive])
        else:
            box_loss = predictions[..., 1:5].sum() * 0.0
            class_loss = predictions[..., 5:].sum() * 0.0

        total = objectness_loss + 5.0 * box_loss + class_loss
        return {
            "loss": total,
            "objectness": objectness_loss.detach(),
            "box": box_loss.detach(),
            "class": class_loss.detach(),
        }
