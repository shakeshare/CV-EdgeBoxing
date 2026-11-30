import torch
from torch import nn
from torch.nn import functional as F


class DetectionLoss(nn.Module):
    """Assign objects to available cell slots and optimize box, class, and objectness."""

    def forward(self, predictions, targets):
        if predictions.ndim != 5:
            raise ValueError("predictions must have shape [batch, grid_h, grid_w, slots, fields]")
        batch, grid_h, grid_w, num_slots, _ = predictions.shape
        object_targets = predictions.new_zeros((batch, grid_h, grid_w, num_slots))
        box_targets = predictions.new_zeros((batch, grid_h, grid_w, num_slots, 4))
        class_targets = torch.zeros(
            (batch, grid_h, grid_w, num_slots), dtype=torch.long, device=predictions.device
        )

        for batch_index, objects in enumerate(targets):
            objects = objects.to(device=predictions.device, dtype=predictions.dtype)
            assigned_slots = {}
            for obj in objects:
                class_id, x_center, y_center, width, height = obj
                col = min(int(x_center.item() * grid_w), grid_w - 1)
                row = min(int(y_center.item() * grid_h), grid_h - 1)
                cell = (row, col)
                slot = assigned_slots.get(cell, 0)
                if slot >= num_slots:
                    raise ValueError(
                        f"image {batch_index} has more than {num_slots} objects "
                        f"with centers in grid cell (row={row}, col={col})"
                    )
                assigned_slots[cell] = slot + 1
                object_targets[batch_index, row, col, slot] = 1.0
                box_targets[batch_index, row, col, slot] = torch.stack(
                    (x_center * grid_w - col, y_center * grid_h - row, width, height)
                )
                class_targets[batch_index, row, col, slot] = class_id.long()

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
