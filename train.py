"""
Training script for cat detection model with progressive fine-tuning
"""
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import json
import argparse
from tqdm import tqdm
import numpy as np

from model import CatDetector
from dataset import CatDataset, load_annotations, collate_fn
from losses import DetectorLoss
from utils import save_checkpoint, load_checkpoint, AverageMeter


def train_epoch(model, dataloader, optimizer, loss_fn, device, epoch):
    """Train for one epoch"""
    model.train()
    losses = AverageMeter()
    heatmap_losses = AverageMeter()
    bbox_losses = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch in pbar:
        images = batch['images'].to(device)
        bboxes = batch['bboxes'].to(device)
        heatmap_targets = batch['heatmap_targets'].to(device)
        
        # Forward pass
        pred_heat, pred_bbox = model(images)
        
        # Prepare heatmap targets (expand to match spatial dimensions if needed)
        if pred_heat.dim() == 4:
            # Spatial heatmap: create target heatmap
            B, C, H, W = pred_heat.shape
            target_heat_spatial = heatmap_targets.view(B, 1, 1, 1).expand(B, 1, H, W)
        else:
            target_heat_spatial = heatmap_targets
        
        # Compute loss
        loss_dict = loss_fn(pred_heat, target_heat_spatial, pred_bbox, bboxes)
        
        # Backward pass
        optimizer.zero_grad()
        loss_dict['total_loss'].backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Update metrics
        losses.update(loss_dict['total_loss'].item(), images.size(0))
        heatmap_losses.update(loss_dict['heatmap_loss'].item(), images.size(0))
        bbox_losses.update(loss_dict['bbox_loss'].item(), images.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'heat': f'{heatmap_losses.avg:.4f}',
            'bbox': f'{bbox_losses.avg:.4f}'
        })
    
    return losses.avg, heatmap_losses.avg, bbox_losses.avg


def validate(model, dataloader, loss_fn, device):
    """Validate the model"""
    model.eval()
    losses = AverageMeter()
    heatmap_losses = AverageMeter()
    bbox_losses = AverageMeter()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validation'):
            images = batch['images'].to(device)
            bboxes = batch['bboxes'].to(device)
            heatmap_targets = batch['heatmap_targets'].to(device)
            
            # Forward pass
            pred_heat, pred_bbox = model(images)
            
            # Prepare heatmap targets
            if pred_heat.dim() == 4:
                B, C, H, W = pred_heat.shape
                target_heat_spatial = heatmap_targets.view(B, 1, 1, 1).expand(B, 1, H, W)
            else:
                target_heat_spatial = heatmap_targets
            
            # Compute loss
            loss_dict = loss_fn(pred_heat, target_heat_spatial, pred_bbox, bboxes)
            
            # Update metrics
            losses.update(loss_dict['total_loss'].item(), images.size(0))
            heatmap_losses.update(loss_dict['heatmap_loss'].item(), images.size(0))
            bbox_losses.update(loss_dict['bbox_loss'].item(), images.size(0))
    
    return losses.avg, heatmap_losses.avg, bbox_losses.avg


def main():
    parser = argparse.ArgumentParser(description='Train Cat Detection Model')
    parser.add_argument('--data-dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--annotations', type=str, required=True, help='Path to annotations JSON file')
    parser.add_argument('--output-dir', type=str, default='./checkpoints', help='Output directory for checkpoints')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--tile-size', type=int, default=224, help='Tile size')
    parser.add_argument('--overlap', type=float, default=0.3, help='Tile overlap ratio')
    parser.add_argument('--val-split', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--phase', type=int, default=1, choices=[1, 2], 
                       help='Training phase: 1=heads only, 2=full fine-tuning')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load annotations
    print('Loading annotations...')
    annotations = load_annotations(args.annotations)
    print(f'Loaded {len(annotations)} images')
    
    # Split train/val
    np.random.seed(42)
    indices = np.random.permutation(len(annotations))
    split_idx = int(len(annotations) * (1 - args.val_split))
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_annotations = [annotations[i] for i in train_indices]
    val_annotations = [annotations[i] for i in val_indices]
    
    print(f'Train: {len(train_annotations)}, Val: {len(val_annotations)}')
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    print('Creating datasets...')
    train_dataset = CatDataset(
        train_annotations,
        args.data_dir,
        transform=train_transform,
        tile_size=args.tile_size,
        overlap=args.overlap
    )
    val_dataset = CatDataset(
        val_annotations,
        args.data_dir,
        transform=val_transform,
        tile_size=args.tile_size,
        overlap=args.overlap
    )
    
    print(f'Train tiles: {len(train_dataset)}, Val tiles: {len(val_dataset)}')
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    # Model
    print('Creating model...')
    model = CatDetector(num_classes=1, pretrained=True).to(device)
    
    # Phase 1: Freeze backbone, train only heads
    if args.phase == 1:
        print('Phase 1: Freezing backbone, training heads only')
        model.freeze_backbone()
        lr = args.lr
    else:
        print('Phase 2: Fine-tuning full model')
        model.unfreeze_backbone()
        lr = args.lr * 0.1  # Lower LR for fine-tuning
    
    # Loss function
    loss_fn = DetectorLoss(heatmap_weight=1.0, bbox_weight=1.0, use_giou=True)
    
    # Optimizer
    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        momentum=args.momentum,
        weight_decay=1e-4
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f'Resumed from epoch {start_epoch}')
    
    # Training loop
    print('Starting training...')
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_heat, train_bbox = train_epoch(
            model, train_loader, optimizer, loss_fn, device, epoch
        )
        
        # Validate
        val_loss, val_heat, val_bbox = validate(model, val_loader, loss_fn, device)
        
        # Update learning rate
        scheduler.step()
        
        # Print metrics
        print(f'\nEpoch {epoch+1}/{args.epochs}:')
        print(f'  Train Loss: {train_loss:.4f} (Heat: {train_heat:.4f}, BBox: {train_bbox:.4f})')
        print(f'  Val Loss: {val_loss:.4f} (Heat: {val_heat:.4f}, BBox: {val_bbox:.4f})')
        print(f'  LR: {scheduler.get_last_lr()[0]:.6f}')
        
        # Save checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'phase': args.phase
        }
        
        save_checkpoint(checkpoint, args.output_dir, is_best=is_best, epoch=epoch+1)
    
    print('Training completed!')


if __name__ == '__main__':
    main()

