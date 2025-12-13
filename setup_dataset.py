"""
Simplified dataset setup script with step-by-step instructions
"""
import os
import sys
from pathlib import Path


def check_dependencies():
    """Check if required dependencies are installed"""
    missing = []
    
    try:
        import requests
    except ImportError:
        missing.append("requests")
    
    try:
        from pycocotools.coco import COCO
    except ImportError:
        missing.append("pycocotools")
    
    if missing:
        print("="*60)
        print("Missing Dependencies")
        print("="*60)
        print(f"\nPlease install: {', '.join(missing)}")
        print("\nInstall commands:")
        if "requests" in missing:
            print("  pip install requests")
        if "pycocotools" in missing:
            print("  pip install pycocotools")
            print("  # On Windows: pip install pycocotools-windows")
        print("\nOr install all dependencies:")
        print("  pip install -r requirements.txt")
        return False
    
    return True


def main():
    print("="*60)
    print("Dataset Setup for Cat Detection Model")
    print("="*60)
    
    if not check_dependencies():
        print("\n⚠️  Please install missing dependencies first.")
        return
    
    print("\n✅ All dependencies are installed!")
    print("\n" + "="*60)
    print("Dataset Download Options")
    print("="*60)
    
    print("\n1. COCO Dataset (Recommended - Free, High Quality)")
    print("   Command:")
    print("   python download_dataset.py --dataset coco --max-images 100")
    print("\n   This will:")
    print("   - Download 100 cat images from COCO validation set")
    print("   - Extract bounding box annotations")
    print("   - Create annotations.json in correct format")
    print("   - Save everything to ./data/")
    
    print("\n2. Custom Images (Manual Annotation Required)")
    print("   Steps:")
    print("   a) Place images in ./data/images/")
    print("   b) Create annotations template:")
    print("      python prepare_dataset_alternative.py --create-annotations --images-dir ./data/images")
    print("   c) Annotate using LabelImg or similar tool")
    print("   d) Update annotations.json with bounding boxes")
    
    print("\n3. Kaggle Datasets")
    print("   - Install: pip install kaggle")
    print("   - Get API key from kaggle.com/account")
    print("   - Download dataset and convert annotations")
    
    print("\n" + "="*60)
    print("Quick Start: Download COCO Dataset")
    print("="*60)
    
    response = input("\nWould you like to download COCO dataset now? (y/n): ").strip().lower()
    
    if response == 'y':
        num_images = input("How many images? (default: 100): ").strip()
        num_images = int(num_images) if num_images.isdigit() else 100
        
        print(f"\nDownloading {num_images} images from COCO dataset...")
        print("This may take a few minutes depending on your internet connection.\n")
        
        os.system(f'python download_dataset.py --dataset coco --max-images {num_images}')
        
        print("\n" + "="*60)
        print("Next Steps")
        print("="*60)
        print("\n1. Verify dataset:")
        print("   Check that ./data/images/ contains images")
        print("   Check that ./data/annotations.json exists")
        print("\n2. Start training:")
        print("   python train.py --data-dir ./data/images --annotations ./data/annotations.json --phase 1")
    else:
        print("\nTo download later, run:")
        print("  python download_dataset.py --dataset coco --max-images 100")
        print("\nOr see DATASET_GUIDE.md for detailed instructions.")


if __name__ == '__main__':
    main()

