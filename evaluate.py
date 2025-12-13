"""
Evaluation script for cat detection model
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
import os
import numpy as np
from tqdm import tqdm

from model import CatDetector
from dataset import CatDataset, load_annotations, collate_fn
from utils import compute_iou, compute_mae, AverageMeter, visualize_prediction
from losses import box_iou


def evaluate_model(
    model,
    dataloader,
    device,
    save_visualizations=False,
    vis_dir=None,
    num_vis=10
):
    """
    Evaluate model and compute metrics.
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    ious = []
    maes = []
    heatmap_accs = []
    
    vis_count = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc='Evaluating')):
            images = batch['images'].to(device)
            bboxes = batch['bboxes'].to(device)
            heatmap_targets = batch['heatmap_targets'].to(device)
            
            # Forward pass
            pred_heat, pred_bbox = model(images)
            
            # Compute IoU for each sample
            for i in range(images.size(0)):
                pred_box = pred_bbox[i]
                target_box = bboxes[i]
                
                # IoU
                iou = compute_iou(pred_box, target_box)
                ious.append(iou.item())
                
                # MAE
                mae = compute_mae(pred_box.unsqueeze(0), target_box.unsqueeze(0))
                maes.append(mae)
                
                # Heatmap accuracy (threshold at 0.5)
                if pred_heat.dim() == 4:
                    heat_pred = pred_heat[i].mean().item()
                else:
                    heat_pred = pred_heat[i].item()
                heat_target = heatmap_targets[i].item()
                heatmap_accs.append(1.0 if abs(heat_pred - heat_target) < 0.5 else 0.0)
                
                # Save visualizations
                if save_visualizations and vis_count < num_vis:
                    from PIL import Image
                    import torchvision.transforms as T
                    
                    # Denormalize image
                    img_tensor = images[i].cpu()
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                    img_tensor = img_tensor * std + mean
                    img_tensor = torch.clamp(img_tensor, 0, 1)
                    
                    to_pil = transforms.ToPILImage()
                    img_pil = to_pil(img_tensor)
                    
                    # Get heatmap
                    if pred_heat.dim() == 4:
                        heatmap = pred_heat[i, 0]
                    else:
                        heatmap = None
                    
                    # Get tile coords if available
                    tile_coords = batch.get('tile_coords', [None] * images.size(0))[i]
                    
                    vis_path = os.path.join(vis_dir, f'pred_{vis_count:04d}_iou_{iou.item():.3f}.png')
                    visualize_prediction(
                        img_pil,
                        pred_box,
                        target_box,
                        heatmap,
                        vis_path,
                        tile_coords
                    )
                    vis_count += 1
    
    # Compute statistics
    metrics = {
        'mean_iou': np.mean(ious),
        'median_iou': np.median(ious),
        'std_iou': np.std(ious),
        'mean_mae': np.mean(maes),
        'heatmap_accuracy': np.mean(heatmap_accs),
        'num_samples': len(ious)
    }
    
    # IoU thresholds
    for threshold in [0.5, 0.7, 0.9]:
        metrics[f'accuracy_iou_{threshold}'] = np.mean(np.array(ious) >= threshold)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate Cat Detection Model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--annotations', type=str, required=True, help='Path to annotations JSON file')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--tile-size', type=int, default=224, help='Tile size')
    parser.add_argument('--overlap', type=float, default=0.3, help='Tile overlap ratio')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--save-vis', action='store_true', help='Save visualization images')
    parser.add_argument('--vis-dir', type=str, default='./visualizations', help='Directory for visualizations')
    parser.add_argument('--num-vis', type=int, default=20, help='Number of visualizations to save')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load model
    print('Loading model...')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = CatDetector(num_classes=1, pretrained=False).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print('Model loaded successfully')
    
    # Load annotations
    print('Loading annotations...')
    annotations = load_annotations(args.annotations)
    print(f'Loaded {len(annotations)} images')
    
    # Transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Dataset
    dataset = CatDataset(
        annotations,
        args.data_dir,
        transform=transform,
        tile_size=args.tile_size,
        overlap=args.overlap
    )
    print(f'Created dataset with {len(dataset)} tiles')
    
    # Data loader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    # Create visualization directory
    if args.save_vis:
        os.makedirs(args.vis_dir, exist_ok=True)
    
    # Evaluate
    print('Evaluating model...')
    metrics = evaluate_model(
        model,
        dataloader,
        device,
        save_visualizations=args.save_vis,
        vis_dir=args.vis_dir,
        num_vis=args.num_vis
    )
    
    # Print results
    print('\n' + '='*50)
    print('Evaluation Results')
    print('='*50)
    print(f'Number of samples: {metrics["num_samples"]}')
    print(f'\nIoU Metrics:')
    print(f'  Mean IoU: {metrics["mean_iou"]:.4f}')
    print(f'  Median IoU: {metrics["median_iou"]:.4f}')
    print(f'  Std IoU: {metrics["std_iou"]:.4f}')
    print(f'\nIoU Accuracy:')
    for threshold in [0.5, 0.7, 0.9]:
        print(f'  IoU >= {threshold}: {metrics[f"accuracy_iou_{threshold}"]:.4f}')
    print(f'\nOther Metrics:')
    print(f'  Mean MAE: {metrics["mean_mae"]:.4f}')
    print(f'  Heatmap Accuracy: {metrics["heatmap_accuracy"]:.4f}')
    print('='*50)
    
    if args.save_vis:
        print(f'\nVisualizations saved to: {args.vis_dir}')


if __name__ == '__main__':
    main()

