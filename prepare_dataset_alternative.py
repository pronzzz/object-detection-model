"""
Alternative dataset preparation script using publicly available image sources
This script provides multiple options for getting cat images
"""
import os
import json
import requests
from pathlib import Path
from tqdm import tqdm
import argparse
from PIL import Image
import io


def download_images_from_pexels(output_dir: str, num_images: int = 50, query: str = 'cat'):
    """
    Download images from Pexels (free stock photos, no API key required for basic use)
    Note: This uses a public endpoint - for production, use official Pexels API
    """
    print(f"\nDownloading {num_images} images from Pexels (query: '{query}')...")
    print("Note: Pexels provides free stock photos. For production, use their official API.")
    
    images_dir = Path(output_dir) / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Pexels public search (this is a simplified approach)
    # For production, register at https://www.pexels.com/api/ and use their API
    print("\n⚠️  For automated downloads, please:")
    print("1. Register at https://www.pexels.com/api/")
    print("2. Get your API key")
    print("3. Use the official Pexels Python SDK")
    print("\nAlternatively, use the COCO dataset which doesn't require API keys.")
    
    return None


def create_annotations_from_directory(
    images_dir: str,
    output_file: str,
    bbox_generator: str = 'manual'
):
    """
    Create annotations file from a directory of images.
    For bbox_generator='manual', creates empty bboxes that need to be filled.
    For bbox_generator='auto', you would need an object detection model (chicken-egg problem).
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
    
    print(f"\n✅ Created annotations file: {output_file}")
    print(f"   Found {len(annotations)} images")
    print(f"   ⚠️  Note: Bounding boxes are empty - you need to annotate them manually")
    print(f"   Consider using tools like:")
    print(f"   - LabelImg: https://github.com/tzutalin/labelImg")
    print(f"   - CVAT: https://cvat.org/")
    print(f"   - Roboflow: https://roboflow.com/")
    
    return annotations


def download_sample_cat_images(output_dir: str, num_images: int = 20):
    """
    Download sample cat images from a public source.
    This uses a simple approach with publicly available image URLs.
    """
    print(f"\nDownloading {num_images} sample cat images...")
    
    images_dir = Path(output_dir) / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample public image URLs (these are example URLs - in practice, use proper sources)
    # Note: These are placeholder URLs - you should use actual image sources
    sample_urls = [
        # These would be actual image URLs from a public dataset
        # For demonstration, we'll create a template
    ]
    
    print("\n⚠️  For actual image downloads, use one of these options:")
    print("1. COCO dataset (recommended): python download_dataset.py --dataset coco")
    print("2. Download from Kaggle datasets")
    print("3. Use official APIs (Pexels, Unsplash, etc.)")
    print("4. Manual download and annotation")
    
    return None


def setup_kaggle_dataset(dataset_name: str, output_dir: str):
    """
    Instructions for downloading from Kaggle
    """
    print(f"\nTo download dataset '{dataset_name}' from Kaggle:")
    print("1. Install Kaggle API: pip install kaggle")
    print("2. Get your API credentials from https://www.kaggle.com/account")
    print("3. Place kaggle.json in ~/.kaggle/ (or set KAGGLE_USERNAME and KAGGLE_KEY)")
    print("4. Run: kaggle datasets download -d {dataset_name}")
    print("5. Extract and organize the files")
    print("\nPopular cat detection datasets on Kaggle:")
    print("  - Search for 'cat detection' or 'object detection'")
    print("  - Many datasets include annotations in various formats")


def main():
    parser = argparse.ArgumentParser(
        description='Alternative dataset preparation methods',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use COCO dataset (recommended)
  python download_dataset.py --dataset coco --max-images 100
  
  # Create annotations template from existing images
  python prepare_dataset_alternative.py --create-annotations --images-dir ./my_images
        """
    )
    
    parser.add_argument('--create-annotations', action='store_true',
                       help='Create annotations.json from images directory')
    parser.add_argument('--images-dir', type=str, default='./data/images',
                       help='Directory containing images')
    parser.add_argument('--output-file', type=str, default='./data/annotations.json',
                       help='Output annotations file')
    parser.add_argument('--kaggle-dataset', type=str, default=None,
                       help='Kaggle dataset name (shows instructions)')
    
    args = parser.parse_args()
    
    if args.create_annotations:
        create_annotations_from_directory(
            args.images_dir,
            args.output_file
        )
    elif args.kaggle_dataset:
        setup_kaggle_dataset(args.kaggle_dataset, './data')
    else:
        print("="*60)
        print("Dataset Preparation - Alternative Methods")
        print("="*60)
        print("\nRecommended: Use COCO dataset")
        print("  python download_dataset.py --dataset coco --max-images 100")
        print("\nOther options:")
        print("  1. Kaggle datasets (requires API setup)")
        print("  2. Manual download + annotation tools")
        print("  3. Public APIs (Pexels, Unsplash - require API keys)")
        print("\nFor existing images, create annotations template:")
        print("  python prepare_dataset_alternative.py --create-annotations --images-dir ./images")


if __name__ == '__main__':
    main()

