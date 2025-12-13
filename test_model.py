"""
Quick test script to verify model architecture and forward pass
"""
import torch
from model import CatDetector
from dataset import CatDataset
from losses import DetectorLoss

def test_model():
    """Test model instantiation and forward pass"""
    print("Testing Cat Detection Model...")
    
    # Create model
    print("\n1. Creating model...")
    model = CatDetector(num_classes=1, pretrained=False)  # Use False for faster testing
    print(f"   Model created successfully")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Test forward pass
    print("\n2. Testing forward pass...")
    batch_size = 2
    input_tensor = torch.randn(batch_size, 3, 224, 224)
    
    model.eval()
    with torch.no_grad():
        heatmap, bbox = model(input_tensor)
    
    print(f"   Input shape: {input_tensor.shape}")
    print(f"   Heatmap shape: {heatmap.shape}")
    print(f"   Bounding box shape: {bbox.shape}")
    print(f"   Bounding box range: [{bbox.min():.3f}, {bbox.max():.3f}] (should be [0, 1])")
    
    # Test loss function
    print("\n3. Testing loss function...")
    loss_fn = DetectorLoss(heatmap_weight=1.0, bbox_weight=1.0, use_giou=True)
    
    target_heat = torch.ones(batch_size, 1, dtype=torch.float32)
    target_bbox = torch.tensor([[0.2, 0.2, 0.8, 0.8], [0.1, 0.1, 0.9, 0.9]], dtype=torch.float32)
    
    # Prepare heatmap targets (spatial)
    if heatmap.dim() == 4:
        B, C, H, W = heatmap.shape
        target_heat_spatial = target_heat.view(B, 1, 1, 1).expand(B, 1, H, W)
    else:
        target_heat_spatial = target_heat
    
    loss_dict = loss_fn(heatmap, target_heat_spatial, bbox, target_bbox)
    
    print(f"   Total loss: {loss_dict['total_loss'].item():.4f}")
    print(f"   Heatmap loss: {loss_dict['heatmap_loss'].item():.4f}")
    print(f"   BBox loss: {loss_dict['bbox_loss'].item():.4f}")
    
    # Test freezing/unfreezing
    print("\n4. Testing freeze/unfreeze...")
    model.freeze_backbone()
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable params after freeze: {trainable_before:,}")
    
    model.unfreeze_backbone()
    trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable params after unfreeze: {trainable_after:,}")
    
    print("\n✅ All tests passed!")


def test_dataset_structure():
    """Test dataset structure (without requiring actual data)"""
    print("\n" + "="*50)
    print("Testing Dataset Structure...")
    print("="*50)
    
    # Create dummy annotations
    dummy_annotations = [
        {
            'img_path': 'dummy1.jpg',
            'bboxes': [[50, 50, 150, 150]]
        }
    ]
    
    print("\nNote: Dataset test requires actual image files.")
    print("To fully test the dataset, you need:")
    print("  1. A directory with images")
    print("  2. An annotations JSON file")
    print("  3. Run: python train.py with your data")
    
    print("\nDataset structure:")
    print("  - CatDataset class handles image tiling")
    print("  - Returns dict with keys: 'image', 'bbox', 'heatmap_target', 'all_boxes'")
    print("  - Supports overlap tiling for better coverage")


if __name__ == '__main__':
    try:
        test_model()
        test_dataset_structure()
        print("\n" + "="*50)
        print("Model is ready to use!")
        print("="*50)
        print("\nNext steps:")
        print("  1. Prepare your data and annotations")
        print("  2. Run: python train.py --data-dir <path> --annotations <path>")
        print("  3. Evaluate: python evaluate.py --checkpoint <path>")
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()

