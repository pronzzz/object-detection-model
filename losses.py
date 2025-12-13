"""
Loss functions for object detection: IoU-based losses and combined detector loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
try:
    import torchvision.ops as ops
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False
    print("Warning: torchvision.ops not available. Using fallback IoU implementation.")


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.
    
    Args:
        boxes1: (N, 4) tensor in format [x_min, y_min, x_max, y_max]
        boxes2: (M, 4) tensor in format [x_min, y_min, x_max, y_max]
    
    Returns:
        (N, M) IoU matrix
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    # Compute intersection
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[:, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[:, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[:, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[:, 3])
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    
    # Compute union
    union_area = area1[:, None] + area2 - inter_area
    
    iou = inter_area / (union_area + 1e-6)
    return iou


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute Generalized IoU (GIoU) between two sets of boxes.
    
    Args:
        boxes1: (N, 4) tensor in format [x_min, y_min, x_max, y_max]
        boxes2: (M, 4) tensor in format [x_min, y_min, x_max, y_max]
    
    Returns:
        (N, M) GIoU matrix
    """
    if TORCHVISION_AVAILABLE:
        return ops.generalized_box_iou(boxes1, boxes2)
    
    # Fallback implementation
    iou = box_iou(boxes1, boxes2)
    
    # Compute enclosing box
    enclose_x1 = torch.min(boxes1[:, None, 0], boxes2[:, 0])
    enclose_y1 = torch.min(boxes1[:, None, 1], boxes2[:, 1])
    enclose_x2 = torch.max(boxes1[:, None, 2], boxes2[:, 2])
    enclose_y2 = torch.max(boxes1[:, None, 3], boxes2[:, 3])
    
    enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1)
    
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[:, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[:, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[:, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[:, 3])
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    union_area = area1[:, None] + area2 - inter_area
    
    giou = iou - (enclose_area - union_area) / (enclose_area + 1e-6)
    return giou


class GIoULoss(nn.Module):
    """Generalized IoU Loss for bounding box regression"""
    
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_boxes: (N, 4) predicted boxes [x_min, y_min, x_max, y_max]
            target_boxes: (N, 4) target boxes [x_min, y_min, x_max, y_max]
        """
        giou = generalized_box_iou(pred_boxes, target_boxes)
        # Get diagonal (matching pairs)
        if giou.dim() == 2 and giou.shape[0] == giou.shape[1]:
            giou = giou.diag()
        else:
            # If shapes don't match, compute pairwise
            giou = torch.diagonal(giou)
        
        loss = 1 - giou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class FocalIoULoss(nn.Module):
    """
    Focal IoU Loss: Combines IoU loss with focal weighting to focus on hard examples
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_boxes: (N, 4) predicted boxes
            target_boxes: (N, 4) target boxes
        """
        iou = box_iou(pred_boxes, target_boxes)
        if iou.dim() == 2:
            iou = iou.diag()
        
        # IoU loss
        iou_loss = 1 - iou
        
        # Focal weight
        focal_weight = self.alpha * (iou_loss ** self.gamma)
        loss = focal_weight * iou_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class DetectorLoss(nn.Module):
    """
    Combined loss for object detection:
    - BCE loss for heatmap (classification)
    - IoU-based loss for bounding box regression
    """
    
    def __init__(
        self,
        heatmap_weight: float = 1.0,
        bbox_weight: float = 1.0,
        use_giou: bool = True,
        use_focal: bool = False
    ):
        super().__init__()
        self.heatmap_weight = heatmap_weight
        self.bbox_weight = bbox_weight
        self.bce = nn.BCELoss()
        
        if use_focal:
            self.bbox_loss = FocalIoULoss()
        elif use_giou:
            self.bbox_loss = GIoULoss()
        else:
            # Fallback to MSE
            self.bbox_loss = nn.MSELoss()
            self.use_mse = True
            self.use_giou = False
        self.use_mse = not (use_giou or use_focal)
    
    def forward(
        self,
        pred_heat: torch.Tensor,
        target_heat: torch.Tensor,
        pred_box: torch.Tensor,
        target_box: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred_heat: (B, 1, H, W) or (B, 1) predicted heatmap
            target_heat: (B, 1, H, W) or (B, 1) target heatmap
            pred_box: (B, 4) predicted boxes [x_min, y_min, x_max, y_max]
            target_box: (B, 4) target boxes [x_min, y_min, x_max, y_max]
        
        Returns:
            Dictionary with total loss and component losses
        """
        # Heatmap loss
        # Handle both spatial heatmaps and scalar predictions
        if pred_heat.dim() == 4:
            # Spatial heatmap: average over spatial dimensions
            pred_heat = pred_heat.mean(dim=(2, 3))
        if target_heat.dim() == 4:
            target_heat = target_heat.mean(dim=(2, 3))
        
        # Ensure same shape
        if pred_heat.shape != target_heat.shape:
            if pred_heat.dim() == 2 and target_heat.dim() == 1:
                target_heat = target_heat.unsqueeze(1)
        
        loss_heat = self.bce(pred_heat, target_heat)
        
        # Bounding box loss
        if self.use_mse:
            loss_box = self.bbox_loss(pred_box, target_box)
        else:
            loss_box = self.bbox_loss(pred_box, target_box)
        
        # Combined loss
        total_loss = self.heatmap_weight * loss_heat + self.bbox_weight * loss_box
        
        return {
            'total_loss': total_loss,
            'heatmap_loss': loss_heat,
            'bbox_loss': loss_box
        }

