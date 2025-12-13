"""
Dataset class with dynamic tiling and annotation loading
"""
import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from typing import List, Dict, Tuple, Optional


class CatDataset(Dataset):
    """
    Dataset with dynamic context-aware tiling for cat detection.
    Splits images into overlapping tiles and assigns bounding boxes to each tile.
    """
    
    def __init__(
        self,
        annotations: List[Dict],
        img_dir: str,
        transform=None,
        tile_size: int = 224,
        overlap: float = 0.3,
        min_box_area: float = 0.01
    ):
        """
        Args:
            annotations: List of dicts with keys 'img_path' and 'bboxes'
                        bboxes format: [[x_min, y_min, x_max, y_max], ...] in pixel coordinates
            img_dir: Directory containing images
            transform: Image transforms
            tile_size: Size of each tile (square)
            overlap: Overlap ratio between tiles (0.0 to 1.0)
            min_box_area: Minimum normalized box area to keep a tile
        """
        self.annotations = annotations
        self.img_dir = img_dir
        self.transform = transform
        self.tile_size = tile_size
        self.overlap = overlap
        self.min_box_area = min_box_area
        
        # Pre-compute all tiles
        self.tiles = []
        self.tile_metadata = []
        
        for idx, record in enumerate(annotations):
            img_path = os.path.join(img_dir, record['img_path'])
            if not os.path.exists(img_path):
                print(f"Warning: Image not found: {img_path}")
                continue
            
            img = Image.open(img_path).convert('RGB')
            w, h = img.size
            step = int(self.tile_size * (1 - self.overlap))
            
            # Generate tiles
            for y in range(0, max(1, h - self.tile_size + 1), step):
                for x in range(0, max(1, w - self.tile_size + 1), step):
                    # Ensure tile doesn't exceed image bounds
                    x_end = min(x + self.tile_size, w)
                    y_end = min(y + self.tile_size, h)
                    
                    # Adjust if tile is smaller than tile_size (edge case)
                    if x_end - x < self.tile_size or y_end - y < self.tile_size:
                        x = max(0, x_end - self.tile_size)
                        y = max(0, y_end - self.tile_size)
                        x_end = min(x + self.tile_size, w)
                        y_end = min(y + self.tile_size, h)
                    
                    tile = img.crop((x, y, x_end, y_end))
                    
                    # Resize if needed (edge tiles)
                    if tile.size != (self.tile_size, self.tile_size):
                        tile = tile.resize((self.tile_size, self.tile_size), Image.BILINEAR)
                    
                    # Find boxes that overlap with this tile
                    boxes = []
                    for box in record['bboxes']:
                        bx1, by1, bx2, by2 = box
                        
                        # Check if box overlaps with tile
                        if bx2 > x and bx1 < x_end and by2 > y and by1 < y_end:
                            # Compute intersection
                            inter_x1 = max(bx1, x)
                            inter_y1 = max(by1, y)
                            inter_x2 = min(bx2, x_end)
                            inter_y2 = min(by2, y_end)
                            
                            # Normalize to tile coordinates [0, 1]
                            nx1 = (inter_x1 - x) / self.tile_size
                            ny1 = (inter_y1 - y) / self.tile_size
                            nx2 = (inter_x2 - x) / self.tile_size
                            ny2 = (inter_y2 - y) / self.tile_size
                            
                            # Clamp to [0, 1]
                            nx1 = max(0.0, min(1.0, nx1))
                            ny1 = max(0.0, min(1.0, ny1))
                            nx2 = max(0.0, min(1.0, nx2))
                            ny2 = max(0.0, min(1.0, ny2))
                            
                            # Check minimum area
                            area = (nx2 - nx1) * (ny2 - ny1)
                            if area >= min_box_area:
                                boxes.append([nx1, ny1, nx2, ny2])
                    
                    # Only keep tiles with at least one box
                    if boxes:
                        self.tiles.append((tile, boxes, idx, (x, y, x_end, y_end)))
                        self.tile_metadata.append({
                            'img_idx': idx,
                            'tile_coords': (x, y, x_end, y_end),
                            'num_boxes': len(boxes)
                        })
    
    def __len__(self):
        return len(self.tiles)
    
    def __getitem__(self, idx):
        tile, boxes, img_idx, tile_coords = self.tiles[idx]
        
        # Apply transforms
        if self.transform:
            tile = self.transform(tile)
        else:
            # Default: convert to tensor
            from torchvision import transforms
            tile = transforms.ToTensor()(tile)
        
        # Convert boxes to tensor
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        
        # Create heatmap target (simplified: 1 if box exists, 0 otherwise)
        # For simplicity, we'll use a single box per tile (the largest one)
        if len(boxes) > 0:
            # Use the largest box
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
            largest_idx = np.argmax(areas)
            target_box = boxes_tensor[largest_idx]
        else:
            target_box = torch.zeros(4, dtype=torch.float32)
        
        # Heatmap target: create a simple binary mask
        # For now, we'll use a single value (1.0 if box exists)
        heatmap_target = torch.tensor(1.0 if len(boxes) > 0 else 0.0, dtype=torch.float32)
        
        return {
            'image': tile,
            'bbox': target_box,
            'heatmap_target': heatmap_target,
            'all_boxes': boxes_tensor,
            'img_idx': img_idx,
            'tile_coords': tile_coords
        }


def load_annotations(json_path: str) -> List[Dict]:
    """
    Load annotations from JSON file.
    
    Expected JSON format:
    [
        {
            "img_path": "image1.jpg",
            "bboxes": [[x_min, y_min, x_max, y_max], ...]
        },
        ...
    ]
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def collate_fn(batch):
    """Custom collate function for batching"""
    images = torch.stack([item['image'] for item in batch])
    bboxes = torch.stack([item['bbox'] for item in batch])
    heatmap_targets = torch.stack([item['heatmap_target'] for item in batch])
    
    return {
        'images': images,
        'bboxes': bboxes,
        'heatmap_targets': heatmap_targets,
        'all_boxes': [item['all_boxes'] for item in batch],
        'img_indices': [item['img_idx'] for item in batch],
        'tile_coords': [item['tile_coords'] for item in batch]
    }

