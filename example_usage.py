"""
Example usage script demonstrating how to use the cat detection model
"""
import torch
from torchvision import transforms
from PIL import Image
import json
import os

from model import CatDetector
from dataset import CatDataset, load_annotations
from utils import visualize_prediction, create_sample_annotations


def example_create_annotations():
    """Example: Create a sample annotations file"""
    print("Creating sample annotations file...")
    create_sample_annotations('sample_annotations.json', num_samples=5)
    print("Edit sample_annotations.json with your actual image paths and bounding boxes")


def example_load_and_inspect_dataset():
    """Example: Load dataset and inspect"""
    # First, create sample annotations (you would use your real annotations)
    annotations = [
        {
            'img_path': 'cat1.jpg',
            'bboxes': [[100, 100, 200, 200]]  # x_min, y_min, x_max, y_max
        },
        {
            'img_path': 'cat2.jpg',
            'bboxes': [[50, 50, 150, 150], [200, 200, 300, 300]]  # Multiple boxes
        }
    ]
    
    # Save to JSON
    with open('example_annotations.json', 'w') as f:
        json.dump(annotations, f, indent=2)
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create dataset (assuming images are in './data/images')
    # dataset = CatDataset(
    #     annotations,
    #     img_dir='./data/images',
    #     transform=transform,
    #     tile_size=224,
    #     overlap=0.3
    # )
    # 
    # print(f"Dataset created with {len(dataset)} tiles")
    # 
    # # Get a sample
    # sample = dataset[0]
    # print(f"Sample keys: {sample.keys()}")
    # print(f"Image shape: {sample['image'].shape}")
    # print(f"Bounding box: {sample['bbox']}")
    
    print("Example dataset loading code (commented out - uncomment when you have real data)")


def example_inference():
    """Example: Load model and run inference"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = CatDetector(num_classes=1, pretrained=True).to(device)
    model.eval()
    
    # Load checkpoint if available
    checkpoint_path = './checkpoints/checkpoint_best.pth'
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        print("No checkpoint found. Using pre-trained weights only.")
    
    # Prepare input image
    # Load and preprocess image
    # image_path = 'path/to/your/image.jpg'
    # image = Image.open(image_path).convert('RGB')
    # 
    # transform = transforms.Compose([
    #     transforms.Resize((224, 224)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # ])
    # 
    # input_tensor = transform(image).unsqueeze(0).to(device)
    # 
    # # Run inference
    # with torch.no_grad():
    #     heatmap, bbox = model(input_tensor)
    # 
    # print(f"Heatmap shape: {heatmap.shape}")
    # print(f"Bounding box: {bbox[0]}")
    # 
    # # Visualize
    # visualize_prediction(
    #     image,
    #     bbox[0],
    #     heatmap=heatmap[0, 0] if heatmap.dim() == 4 else None,
    #     save_path='prediction.png'
    # )
    
    print("Example inference code (commented out - uncomment when you have a trained model)")


def example_training_workflow():
    """Example: Complete training workflow"""
    print("""
    Complete Training Workflow:
    
    1. Prepare your data:
       - Organize images in a directory (e.g., ./data/images)
       - Create annotations.json with image paths and bounding boxes
    
    2. Phase 1 - Train heads only:
       python train.py \\
           --data-dir ./data/images \\
           --annotations ./data/annotations.json \\
           --output-dir ./checkpoints \\
           --batch-size 8 \\
           --epochs 20 \\
           --lr 1e-3 \\
           --phase 1
    
    3. Phase 2 - Fine-tune full model:
       python train.py \\
           --data-dir ./data/images \\
           --annotations ./data/annotations.json \\
           --output-dir ./checkpoints \\
           --batch-size 8 \\
           --epochs 10 \\
           --lr 1e-4 \\
           --phase 2 \\
           --resume ./checkpoints/checkpoint_best.pth
    
    4. Evaluate:
       python evaluate.py \\
           --checkpoint ./checkpoints/checkpoint_best.pth \\
           --data-dir ./data/images \\
           --annotations ./data/annotations.json \\
           --save-vis \\
           --vis-dir ./visualizations
    """)


if __name__ == '__main__':
    print("="*60)
    print("Cat Detection Model - Example Usage")
    print("="*60)
    print("\n1. Creating sample annotations...")
    example_create_annotations()
    
    print("\n2. Dataset loading example:")
    example_load_and_inspect_dataset()
    
    print("\n3. Inference example:")
    example_inference()
    
    print("\n4. Training workflow:")
    example_training_workflow()
    
    print("\n" + "="*60)
    print("See README.md for detailed documentation")
    print("="*60)

