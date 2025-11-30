# Dataset Download and Preparation - Summary

## ✅ What Was Created

I've created comprehensive scripts to download and prepare datasets from online sources:

### Main Scripts

1. **`download_dataset.py`** - Main script to download COCO dataset
   - Downloads images from COCO (Common Objects in Context) dataset
   - Extracts cat annotations automatically
   - Converts to our annotation format
   - Handles progress bars and error handling

2. **`setup_dataset.py`** - Interactive setup script
   - Checks dependencies
   - Guides you through dataset download
   - Provides step-by-step instructions

3. **`prepare_dataset_alternative.py`** - Alternative methods
   - Create annotations from existing images
   - Instructions for Kaggle, Pexels, etc.
   - Template generation

### Documentation

- **`DATASET_GUIDE.md`** - Comprehensive guide with all options
- Updated **`README.md`** - Added dataset download instructions
- Updated **`QUICKSTART.md`** - Quick start with dataset download

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** On Windows, you may need:
```bash
pip install pycocotools-windows
```

### Step 2: Download Dataset

**Option A: Interactive Setup (Recommended)**
```bash
python setup_dataset.py
```

**Option B: Direct Download**
```bash
# Download 100 cat images from COCO
python download_dataset.py --dataset coco --max-images 100
```

**Option C: More Images**
```bash
# Download 500 images (better for training)
python download_dataset.py --dataset coco --max-images 500 --dataset-type val2017
```

### Step 3: Verify Dataset

After download, you should have:
```
./data/
├── images/              # Cat images (JPG files)
│   ├── 000000000139.jpg
│   ├── 000000000285.jpg
│   └── ...
└── annotations.json     # Annotations in our format
```

Check it:
```bash
python -c "import json; data=json.load(open('data/annotations.json')); print(f'Images: {len(data)}, Boxes: {sum(len(d[\"bboxes\"]) for d in data)}')"
```

### Step 4: Start Training

```bash
python train.py \
    --data-dir ./data/images \
    --annotations ./data/annotations.json \
    --phase 1
```

## 📊 Dataset Options

### COCO Dataset (Recommended)

**Pros:**
- ✅ Free and publicly available
- ✅ High-quality annotations
- ✅ Large variety (5000+ cat images in validation set)
- ✅ Well-maintained and standard

**Download:**
```bash
python download_dataset.py --dataset coco --max-images 100
```

**Available splits:**
- `val2017` - Validation set (~5000 cat images, ~1GB)
- `train2017` - Training set (~12000 cat images, ~20GB)

### Custom Images

If you have your own images:

1. Place images in `./data/images/`
2. Create template:
   ```bash
   python prepare_dataset_alternative.py --create-annotations --images-dir ./data/images
   ```
3. Annotate using [LabelImg](https://github.com/tzutalin/labelImg) or similar
4. Update `annotations.json` with bounding boxes

## 🔧 Command Reference

### Download COCO Dataset

```bash
python download_dataset.py \
    --dataset coco \
    --output-dir ./data \
    --dataset-type val2017 \
    --category cat \
    --max-images 100
```

**Arguments:**
- `--dataset`: `coco` (only option currently)
- `--output-dir`: Where to save data (default: `./data`)
- `--dataset-type`: `train2017` or `val2017` (default: `val2017`)
- `--category`: Category to extract (default: `cat`)
- `--max-images`: Maximum images to download (default: 100)

### Create Annotations Template

```bash
python prepare_dataset_alternative.py \
    --create-annotations \
    --images-dir ./data/images \
    --output-file ./data/annotations.json
```

## 📝 Annotation Format

The downloaded/created `annotations.json` follows this format:

```json
[
  {
    "img_path": "000000000139.jpg",
    "bboxes": [[100, 150, 300, 400], [50, 200, 250, 350]]
  },
  {
    "img_path": "000000000285.jpg",
    "bboxes": [[120, 180, 320, 430]]
  }
]
```

- `img_path`: Filename relative to `--data-dir`
- `bboxes`: List of `[x_min, y_min, x_max, y_max]` in **pixel coordinates**

## ⚠️ Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'requests'`

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: `ModuleNotFoundError: No module named 'pycocotools'`

**Solution (Windows):**
```bash
pip install pycocotools-windows
```

**Solution (Linux/Mac):**
```bash
pip install pycocotools
# Or
conda install -c conda-forge pycocotools
```

### Issue: Download is slow

- COCO images are large, initial download takes time
- Use `--max-images` to limit size
- Consider using `val2017` (smaller) instead of `train2017`

### Issue: Out of disk space

- `val2017` with 100 images: ~50MB
- `val2017` full: ~1GB
- `train2017` full: ~20GB
- Use `--max-images` to limit

## 📚 Additional Resources

- **COCO Dataset**: https://cocodataset.org/
- **LabelImg**: https://github.com/tzutalin/labelImg (for manual annotation)
- **CVAT**: https://cvat.org/ (web-based annotation)
- **Roboflow**: https://roboflow.com/ (annotation platform)

## 🎯 Next Steps

1. ✅ Download dataset using `download_dataset.py`
2. ✅ Verify dataset structure
3. ✅ Start training with `train.py`
4. ✅ Evaluate with `evaluate.py`

See `DATASET_GUIDE.md` for more detailed information!

