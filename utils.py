"""
Utility functions for training, evaluation, and visualization
"""
import torch
import os
import numpy as np
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pathlib import Path
import json
import torchvision.transforms as transforms


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state: Dict, checkpoint_dir: str, is_best: bool = False, epoch: int = None):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save latest checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    torch.save(state, checkpoint_path)
    
    # Save epoch checkpoint
    if epoch is not None:
        epoch_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(state, epoch_path)
    
    # Save best checkpoint
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'checkpoint_best.pth')
        torch.save(state, best_path)
        print(f'Saved best checkpoint to {best_path}')


def load_checkpoint(checkpoint_path: str) -> Dict:
    """Load model checkpoint"""
    return torch.load(checkpoint_path, map_location='cpu')


def compute_iou(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two boxes.
    
    Args:
        box1: (4,) tensor [x_min, y_min, x_max, y_max]
        box2: (4,) tensor [x_min, y_min, x_max, y_max]
    
    Returns:
        IoU value (scalar)
    """
    # Compute intersection
    x1 = max(box1[0].item(), box2[0].item())
    y1 = max(box1[1].item(), box2[1].item())
    x2 = min(box1[2].item(), box2[2].item())
    y2 = min(box1[3].item(), box2[3].item())
    
    if x2 <= x1 or y2 <= y1:
        return torch.tensor(0.0)
    
    inter_area = (x2 - x1) * (y2 - y1)
    
    # Compute union
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    
    iou = inter_area / (union_area + 1e-6)
    return iou


def compute_mae(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> float:
    """
    Compute Mean Absolute Error for bounding box coordinates.
    
    Args:
        pred_boxes: (N, 4) predicted boxes
        target_boxes: (N, 4) target boxes
    
    Returns:
        MAE value
    """
    mae = torch.abs(pred_boxes - target_boxes).mean().item()
    return mae


def denormalize_box(box: torch.Tensor, width: int, height: int) -> Tuple[int, int, int, int]:
    """
    Denormalize box coordinates from [0, 1] to pixel coordinates.
    
    Args:
        box: (4,) tensor [x_min, y_min, x_max, y_max] in [0, 1]
        width: Image width
        height: Image height
    
    Returns:
        Tuple of (x_min, y_min, x_max, y_max) in pixels
    """
    x_min = int(box[0].item() * width)
    y_min = int(box[1].item() * height)
    x_max = int(box[2].item() * width)
    y_max = int(box[3].item() * height)
    return x_min, y_min, x_max, y_max


def visualize_prediction(
    image: Image.Image,
    pred_box: torch.Tensor,
    target_box: torch.Tensor = None,
    heatmap: torch.Tensor = None,
    save_path: str = None,
    tile_coords: Tuple[int, int, int, int] = None
):
    """
    Visualize prediction with bounding box and optional heatmap.
    
    Args:
        image: PIL Image
        pred_box: (4,) predicted box [x_min, y_min, x_max, y_max] normalized
        target_box: (4,) target box (optional)
        heatmap: (H, W) heatmap tensor (optional)
        save_path: Path to save visualization (optional)
        tile_coords: (x, y, x_end, y_end) tile coordinates in original image
    """
    fig, axes = plt.subplots(1, 2 if heatmap is not None else 1, figsize=(12, 6))
    if heatmap is None:
        axes = [axes]
    
    width, height = image.size
    
    # Denormalize boxes
    pred_x1, pred_y1, pred_x2, pred_y2 = denormalize_box(pred_box, width, height)
    
    # Plot image with boxes
    ax = axes[0]
    ax.imshow(image)
    ax.axis('off')
    
    # Draw predicted box (green)
    rect_pred = patches.Rectangle(
        (pred_x1, pred_y1), pred_x2 - pred_x1, pred_y2 - pred_y1,
        linewidth=2, edgecolor='green', facecolor='none', label='Predicted'
    )
    ax.add_patch(rect_pred)
    
    # Draw target box (red) if provided
    if target_box is not None:
        target_x1, target_y1, target_x2, target_y2 = denormalize_box(target_box, width, height)
        rect_target = patches.Rectangle(
            (target_x1, target_y1), target_x2 - target_x1, target_y2 - target_y1,
            linewidth=2, edgecolor='red', facecolor='none', label='Target'
        )
        ax.add_patch(rect_target)
    
    # Draw tile border if provided
    if tile_coords is not None:
        x, y, x_end, y_end = tile_coords
        rect_tile = patches.Rectangle(
            (x, y), x_end - x, y_end - y,
            linewidth=1, edgecolor='blue', facecolor='none', linestyle='--', label='Tile'
        )
        ax.add_patch(rect_tile)
    
    ax.set_title('Bounding Box Prediction')
    ax.legend()
    
    # Plot heatmap if provided
    if heatmap is not None:
        ax = axes[1]
        if heatmap.dim() == 4:
            heatmap = heatmap[0, 0]  # Take first batch, first channel
        elif heatmap.dim() == 3:
            heatmap = heatmap[0]
        
        heatmap_np = heatmap.detach().cpu().numpy()
        im = ax.imshow(heatmap_np, cmap='hot', interpolation='nearest')
        ax.set_title('Heatmap')
        ax.axis('off')
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved visualization to {save_path}')
    else:
        plt.show()
    
    plt.close()


def create_sample_annotations(output_path: str, num_samples: int = 5):
    """
    Create a sample annotations JSON file for testing.
    
    Args:
        output_path: Path to save JSON file
        num_samples: Number of sample entries
    """
    samples = []
    for i in range(num_samples):
        samples.append({
            'img_path': f'sample_{i+1}.jpg',
            'bboxes': [
                [100 + i*50, 100 + i*50, 200 + i*50, 200 + i*50]  # Example boxes
            ]
        })
    
    import json
    with open(output_path, 'w') as f:
        json.dump(samples, f, indent=2)
    
    print(f'Created sample annotations file: {output_path}')
    print('Note: Update img_path and bboxes with your actual data')


def create_annotations_from_directory(
    images_dir: str,
    output_file: str,
    bbox_generator: str = 'manual'
):
    """
    Create annotations file from a directory of images.
    For bbox_generator='manual', creates empty bboxes that need to be filled.
    """
    images_path = Path(images_dir)
    image_files = list(images_path.glob('*.jpg')) + list(images_path.glob('*.png'))
    
    annotations = []
    for img_file in image_files:
        # Load image to get dimensions
        try:
            img = Image.open(img_file)
            w, h = img.size
            
            # Create placeholder annotation (needs manual annotation)
            annotations.append({
                'img_path': img_file.name,
                'bboxes': []  # Empty - needs to be annotated manually or with annotation tool
            })
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
    
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"\\n✅ Created annotations file: {output_file}")
    print(f"   Found {len(annotations)} images")
    print(f"   ⚠️  Note: Bounding boxes are empty - you need to annotate them manually")
    print(f"   Consider using tools like:")
    print(f"   - LabelImg: https://github.com/tzutalin/labelImg")
    print(f"   - CVAT: https://cvat.org/")
    print(f"   - Roboflow: https://roboflow.com/")
    
    return annotations

