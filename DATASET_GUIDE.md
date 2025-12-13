# Dataset Preparation Guide

This guide explains how to download and prepare datasets for the cat detection model.

## Quick Start: COCO Dataset (Recommended)

The COCO (Common Objects in Context) dataset is a large-scale object detection dataset that includes cat annotations. It's free, well-documented, and perfect for getting started.

### Step 1: Install Dependencies

```bash
# Install pycocotools (required for COCO)
pip install pycocotools

# On Windows:
pip install pycocotools-windows

# Or using conda:
conda install -c conda-forge pycocotools
```

### Step 2: Download Dataset

```bash
# Download 100 cat images from COCO validation set
python download_dataset.py --dataset coco --max-images 100

# Or download more images (up to ~5000 cats in val2017)
python download_dataset.py --dataset coco --max-images 500 --dataset-type val2017

# Download from training set (larger, ~12000 cats)
python download_dataset.py --dataset coco --max-images 1000 --dataset-type train2017
```

### Step 3: Verify Dataset

After downloading, you should have:
```
./data/
├── images/           # Downloaded cat images
│   ├── 000000000139.jpg
│   ├── 000000000285.jpg
│   └── ...
└── annotations.json  # Annotations in our format
```

Check the annotations:
```bash
python -c "import json; data=json.load(open('data/annotations.json')); print(f'Images: {len(data)}, Total boxes: {sum(len(d[\"bboxes\"]) for d in data)}')"
```

## Dataset Options

### 1. COCO Dataset (Easiest)

**Pros:**
- Free and publicly available
- High-quality annotations
- Large variety of images
- Well-maintained

**Cons:**
- Large download size (full dataset is ~20GB)
- May need to filter for specific use cases

**Usage:**
```bash
python download_dataset.py --dataset coco --max-images 100
```

### 2. Custom Images with Manual Annotation

If you have your own images:

1. **Organize images:**
   ```bash
   mkdir -p data/images
   # Copy your images to data/images/
   ```

2. **Create annotations template:**
   ```bash
   python prepare_dataset_alternative.py --create-annotations --images-dir ./data/images
   ```

3. **Annotate using tools:**
   - **LabelImg**: `pip install labelImg && labelImg`
   - **CVAT**: Web-based annotation tool
   - **Roboflow**: Online annotation platform

4. **Convert annotations to our format:**
   Edit `annotations.json` with bounding boxes in format:
   ```json
   [
     {
       "img_path": "cat1.jpg",
       "bboxes": [[x_min, y_min, x_max, y_max]]
     }
   ]
   ```

### 3. Kaggle Datasets

Many object detection datasets are available on Kaggle:

1. **Install Kaggle API:**
   ```bash
   pip install kaggle
   ```

2. **Get API credentials:**
   - Go to https://www.kaggle.com/account
   - Create API token
   - Place `kaggle.json` in `~/.kaggle/` (or set environment variables)

3. **Download dataset:**
   ```bash
   kaggle datasets download -d <dataset-name>
   unzip <dataset-name>.zip
   ```

4. **Convert to our format:**
   You'll need to write a conversion script based on the dataset's annotation format.

### 4. Other Public Datasets

- **Open Images Dataset**: Large-scale dataset with object detection annotations
- **Pascal VOC**: Classic computer vision dataset (includes cats)
- **ImageNet**: Large image classification dataset (can be adapted)

## Dataset Statistics

After downloading, check your dataset:

```python
import json
from pathlib import Path

with open('data/annotations.json') as f:
    annotations = json.load(f)

print(f"Total images: {len(annotations)}")
print(f"Total bounding boxes: {sum(len(a['bboxes']) for a in annotations)}")
print(f"Average boxes per image: {sum(len(a['bboxes']) for a in annotations) / len(annotations):.2f}")

# Count images with multiple cats
multi_cat = sum(1 for a in annotations if len(a['bboxes']) > 1)
print(f"Images with multiple cats: {multi_cat}")
```

## Dataset Requirements

### Minimum Requirements
- **Training**: At least 50-100 images (more is better)
- **Validation**: 20% of training data (automatically split)
- **Annotations**: At least one bounding box per image

### Recommended
- **Training**: 200+ images for good performance
- **Diversity**: Various backgrounds, lighting, cat poses
- **Quality**: Clear images with visible cats

### Image Specifications
- **Format**: JPG, PNG (any format PIL can read)
- **Size**: Any size (will be tiled automatically)
- **Resolution**: Higher is better, but model works with various sizes

## Troubleshooting

### Issue: pycocotools installation fails

**Windows:**
```bash
pip install pycocotools-windows
```

**Linux/Mac:**
```bash
# May need Visual C++ build tools on Windows
pip install pycocotools
# Or use conda
conda install -c conda-forge pycocotools
```

### Issue: Download is slow

- COCO images are hosted on fast CDN, but initial download can take time
- Use `--max-images` to limit download size
- Consider using `val2017` (smaller) instead of `train2017`

### Issue: Out of disk space

- COCO validation set: ~1GB for images
- COCO training set: ~20GB for images
- Use `--max-images` to limit size
- Delete zip files after extraction

### Issue: Annotations format error

Make sure your `annotations.json` follows this exact format:
```json
[
  {
    "img_path": "relative/path/to/image.jpg",
    "bboxes": [[x_min, y_min, x_max, y_max]]
  }
]
```

- `img_path` must be relative to `--data-dir`
- `bboxes` must be in pixel coordinates (not normalized)
- Coordinates: [x_min, y_min, x_max, y_max]

## Next Steps

After preparing your dataset:

1. **Verify dataset:**
   ```bash
   python -c "from dataset import load_annotations; print(len(load_annotations('data/annotations.json')))"
   ```

2. **Start training:**
   ```bash
   python train.py --data-dir ./data/images --annotations ./data/annotations.json --phase 1
   ```

3. **Check dataset loading:**
   The training script will show how many tiles were created from your images.

## Additional Resources

- [COCO Dataset](https://cocodataset.org/)
- [LabelImg Annotation Tool](https://github.com/tzutalin/labelImg)
- [CVAT Annotation Tool](https://cvat.org/)
- [Roboflow Platform](https://roboflow.com/)

