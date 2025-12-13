"""
Script to download and prepare dataset from online sources
Supports COCO dataset and custom image URLs
"""
import os
import json
import requests
from tqdm import tqdm
from PIL import Image
import argparse
from pathlib import Path
import shutil

try:
    from pycocotools.coco import COCO
    PYCOCOTOOLS_AVAILABLE = True
except ImportError:
    PYCOCOTOOLS_AVAILABLE = False
    print("Warning: pycocotools not available. Install with: pip install pycocotools")


def download_file(url: str, filepath: str, desc: str = None):
    """Download a file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    with open(filepath, 'wb') as f, tqdm(
        desc=desc or os.path.basename(filepath),
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))


def download_coco_dataset(
    output_dir: str = './data',
    dataset_type: str = 'val2017',
    category_name: str = 'cat',
    max_images: int = None
):
    """
    Download COCO dataset and extract cat annotations
    
    Args:
        output_dir: Output directory for dataset
        dataset_type: 'train2017' or 'val2017'
        category_name: Category to extract (default: 'cat')
        max_images: Maximum number of images to download (None for all)
    """
    print(f"Downloading COCO {dataset_type} dataset...")
    print(f"Extracting category: {category_name}")
    
    data_dir = Path(output_dir)
    images_dir = data_dir / 'images'
    annotations_dir = data_dir / 'annotations'
    
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    
    # COCO dataset URLs
    base_url = "http://images.cocodataset.org"
    
    # Annotations zip file
    ann_zip_file = "annotations/annotations_trainval2017.zip"
    ann_url = f"{base_url}/{ann_zip_file}"
    ann_zip_path = data_dir / "annotations_trainval2017.zip"
    ann_path = annotations_dir / f"instances_{dataset_type}.json"
    
    # Images zip file
    images_zip = f"zips/{dataset_type}.zip"
    images_url = f"{base_url}/{images_zip}"
    images_zip_path = data_dir / f"{dataset_type}.zip"
    
    # Download and extract annotations
    if not ann_path.exists():
        print(f"\nDownloading annotations zip...")
        download_file(ann_url, str(ann_zip_path), "Annotations Zip")
        
        print("Extracting annotations...")
        import zipfile
        with zipfile.ZipFile(ann_zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        # Cleanup zip
        os.remove(ann_zip_path)
    else:
        print(f"Annotations already exist: {ann_path}")
    
    # Load COCO annotations
    if not PYCOCOTOOLS_AVAILABLE:
        print("\nError: pycocotools is required for COCO dataset.")
        print("Install with: pip install pycocotools")
        return None
    
    coco = COCO(str(ann_path))
    
    # Get category ID
    cat_ids = coco.getCatIds(catNms=[category_name])
    if not cat_ids:
        print(f"\nError: Category '{category_name}' not found in COCO dataset.")
        print("Available categories:", [cat['name'] for cat in coco.loadCats(coco.getCatIds())])
        return None
    
    cat_id = cat_ids[0]
    print(f"Found category ID: {cat_id}")
    
    # Get image IDs with this category
    img_ids = coco.getImgIds(catIds=[cat_id])
    print(f"Found {len(img_ids)} images with {category_name}")
    
    if max_images:
        img_ids = img_ids[:max_images]
        print(f"Limiting to {max_images} images")
    
    # Download images
    print(f"\nDownloading images to {images_dir}...")
    annotations_list = []
    
    for idx, img_id in enumerate(tqdm(img_ids, desc="Downloading images")):
        img_info = coco.loadImgs(img_id)[0]
        img_url = img_info['coco_url']
        img_filename = img_info['file_name']
        img_path = images_dir / img_filename
        
        # Download image if not exists
        if not img_path.exists():
            try:
                download_file(img_url, str(img_path), f"Image {idx+1}/{len(img_ids)}")
            except Exception as e:
                print(f"\nError downloading {img_filename}: {e}")
                continue
        
        # Get annotations for this image
        ann_ids = coco.getAnnIds(imgIds=img_id, catIds=[cat_id])
        anns = coco.loadAnns(ann_ids)
        
        # Extract bounding boxes
        bboxes = []
        for ann in anns:
            # COCO format: [x, y, width, height] -> convert to [x_min, y_min, x_max, y_max]
            x, y, w, h = ann['bbox']
            x_min = x
            y_min = y
            x_max = x + w
            y_max = y + h
            bboxes.append([x_min, y_min, x_max, y_max])
        
        if bboxes:
            annotations_list.append({
                'img_path': img_filename,
                'bboxes': bboxes
            })
    
    # Save annotations in our format
    annotations_file = data_dir / 'annotations.json'
    with open(annotations_file, 'w') as f:
        json.dump(annotations_list, f, indent=2)
    
    print(f"\n✅ Dataset prepared successfully!")
    print(f"   Images: {images_dir}")
    print(f"   Annotations: {annotations_file}")
    print(f"   Total images: {len(annotations_list)}")
    print(f"   Total bounding boxes: {sum(len(a['bboxes']) for a in annotations_list)}")
    
    return {
        'images_dir': str(images_dir),
        'annotations_file': str(annotations_file),
        'num_images': len(annotations_list)
    }


def download_from_urls(urls_file: str, output_dir: str = './data/images'):
    """
    Download images from a list of URLs
    
    Args:
        urls_file: Text file with one URL per line
        output_dir: Directory to save images
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(urls_file, 'r') as f:
        urls = [line.strip() for line in f if line.strip()]
    
    print(f"Downloading {len(urls)} images...")
    
    for idx, url in enumerate(tqdm(urls, desc="Downloading")):
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            # Get filename from URL or use index
            filename = url.split('/')[-1]
            if not filename or '.' not in filename:
                filename = f"image_{idx:04d}.jpg"
            
            filepath = output_path / filename
            with open(filepath, 'wb') as f:
                f.write(response.content)
        except Exception as e:
            print(f"\nError downloading {url}: {e}")
    
    print(f"✅ Downloaded images to {output_path}")


def create_sample_dataset_from_unsplash(
    output_dir: str = './data',
    num_images: int = 50,
    query: str = 'cat'
):
    """
    Create a sample dataset by downloading images from Unsplash (requires API key)
    or provide instructions for manual download
    
    Note: Unsplash API requires registration. This function provides a template.
    """
    print(f"\nTo download images from Unsplash:")
    print("1. Register at https://unsplash.com/developers")
    print("2. Get your API access key")
    print("3. Use the Unsplash API to search for images")
    print(f"4. Query: '{query}', Count: {num_images}")
    print("\nAlternatively, use COCO dataset which is free and doesn't require API keys.")
    
    # For now, we'll use COCO instead
    return download_coco_dataset(output_dir, max_images=num_images)


def main():
    parser = argparse.ArgumentParser(description='Download and prepare dataset')
    parser.add_argument('--output-dir', type=str, default='./data', help='Output directory')
    parser.add_argument('--dataset', type=str, choices=['coco', 'urls'], default='coco',
                       help='Dataset source: coco or urls')
    parser.add_argument('--dataset-type', type=str, default='val2017', 
                       choices=['train2017', 'val2017'],
                       help='COCO dataset split (only for coco dataset)')
    parser.add_argument('--category', type=str, default='cat',
                       help='Category to extract (for COCO)')
    parser.add_argument('--max-images', type=int, default=100,
                       help='Maximum number of images to download')
    parser.add_argument('--urls-file', type=str, default=None,
                       help='File with image URLs (one per line, for urls dataset)')
    
    args = parser.parse_args()
    
    if args.dataset == 'coco':
        if not PYCOCOTOOLS_AVAILABLE:
            print("\n" + "="*60)
            print("ERROR: pycocotools is required for COCO dataset")
            print("="*60)
            print("\nInstall it with:")
            print("  pip install pycocotools")
            print("\nOn Windows, you may need:")
            print("  pip install pycocotools-windows")
            print("\nOr use conda:")
            print("  conda install -c conda-forge pycocotools")
            return
        
        result = download_coco_dataset(
            output_dir=args.output_dir,
            dataset_type=args.dataset_type,
            category_name=args.category,
            max_images=args.max_images
        )
        
        if result:
            print("\n" + "="*60)
            print("Dataset ready for training!")
            print("="*60)
            print(f"\nTo start training, run:")
            print(f"  python train.py \\")
            print(f"      --data-dir {result['images_dir']} \\")
            print(f"      --annotations {result['annotations_file']} \\")
            print(f"      --phase 1")
    
    elif args.dataset == 'urls':
        if not args.urls_file:
            print("Error: --urls-file is required for urls dataset")
            return
        
        download_from_urls(args.urls_file, os.path.join(args.output_dir, 'images'))
        print("\nNote: You'll need to create annotations.json manually for downloaded images")


if __name__ == '__main__':
    main()

