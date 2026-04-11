"""Custom IoU loss 
"""

import torch
import torch.nn as nn

class IoULoss(nn.Module):
    """IoU loss for bounding box regression.
    """

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        """
        Initialize the IoULoss module.
        Args:
            eps: Small value to avoid division by zero.
            reduction: Specifies the reduction to apply to the output: 'mean' | 'sum'.
        """
        super().__init__()
        self.eps = eps
        self.reduction = reduction
        # TODO: validate reduction in {"none", "mean", "sum"}.
        validate_reductions = {"none", "mean", "sum"}
        if reduction not in validate_reductions:
            raise ValueError(f"Invalid reduction")

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """Compute IoU loss between predicted and target bounding boxes.
        Args:
            pred_boxes: [B, 4] predicted boxes in (x_center, y_center, width, height) format.
            target_boxes: [B, 4] target boxes in (x_center, y_center, width, height) format."""
        # TODO: implement IoU loss.
        x1_pred = pred_boxes[:, 0] - (pred_boxes[:, 2] / 2)
        x2_pred = pred_boxes[:, 0] + (pred_boxes[:, 2] / 2)
        y1_pred = pred_boxes[:, 1] - (pred_boxes[:, 3] / 2)
        y2_pred = pred_boxes[:, 1] + (pred_boxes[:, 3] / 2)

        x1_target = target_boxes[:, 0] - (target_boxes[:, 2] / 2)
        x2_target = target_boxes[:, 0] + (target_boxes[:, 2] / 2)
        y1_target = target_boxes[:, 1] - (target_boxes[:, 3] / 2)
        y2_target = target_boxes[:, 1] + (target_boxes[:, 3] / 2)

        inter1 = (torch.max(x1_pred, x1_target), torch.max(y1_pred, y1_target))
        inter2 = (torch.min(x2_pred, x2_target), torch.min(y2_pred, y2_target))

        inter_width = torch.clamp(inter2[0] - inter1[0], min = 0.0)
        inter_height = torch.clamp(inter2[1] - inter1[1], min = 0.0)

        inter_area = inter_width * inter_height

        pred_area = pred_boxes[:, 2] * pred_boxes[:, 3]
        target_area = target_boxes[:, 2] * target_boxes[:, 3]
        union_area = pred_area + target_area - inter_area

        iou = inter_area / (union_area + self.eps)
        loss = 1.0 - iou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        
        return loss