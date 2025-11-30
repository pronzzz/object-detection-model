# Quick Start Guide

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python test_model.py
   ```
   This will test the model architecture without requiring data.

## Data Preparation

1. **Organize your images:**
   - Place all images in a directory (e.g., `./data/images/`)
   - Images can be in any common format (JPG, PNG, etc.)

2. **Create annotations file:**
   Create a JSON file (e.g., `annotations.json`) with this format:
   ```json
   [
     {
       "img_path": "cat1.jpg",
       "bboxes": [[x_min, y_min, x_max, y_max]]
     },
     {
       "img_path": "cat2.jpg",
       "bboxes": [[x1, y1, x2, y2], [x3, y3, x4, y4]]
     }
   ]
   ```
   - `img_path`: Relative to your data directory
   - `bboxes`: List of bounding boxes in **pixel coordinates** (not normalized)
   - Multiple boxes per image are supported

3. **Example:**
   ```python
   from utils import create_sample_annotations
   create_sample_annotations('annotations.json', num_samples=10)
   # Then edit the file with your actual data
   ```

## Training

### Step 1: Train Heads Only (Phase 1)

This is faster and more stable. Freezes the VGG-16 backbone and trains only the new layers:

```bash
python train.py \
    --data-dir ./data/images \
    --annotations ./annotations.json \
    --output-dir ./checkpoints \
    --batch-size 8 \
    --epochs 20 \
    --lr 1e-3 \
    --phase 1
```

**Expected output:**
- Checkpoints saved to `./checkpoints/`
- `checkpoint_best.pth` - Best model based on validation loss
- `checkpoint_latest.pth` - Latest checkpoint

### Step 2: Fine-tune Full Model (Phase 2)

After Phase 1, fine-tune the entire model with a lower learning rate:

```bash
python train.py \
    --data-dir ./data/images \
    --annotations ./annotations.json \
    --output-dir ./checkpoints \
    --batch-size 8 \
    --epochs 10 \
    --lr 1e-4 \
    --phase 2 \
    --resume ./checkpoints/checkpoint_best.pth
```

## Evaluation

Evaluate your trained model:

```bash
python evaluate.py \
    --checkpoint ./checkpoints/checkpoint_best.pth \
    --data-dir ./data/images \
    --annotations ./annotations.json \
    --save-vis \
    --vis-dir ./visualizations
```

This will:
- Compute IoU, MAE, and accuracy metrics
- Save visualization images showing predictions vs ground truth
- Print detailed evaluation results

## Common Issues

### Out of Memory
- Reduce `--batch-size` (try 4 or 2)
- Reduce `--tile-size` (try 192 or 160)
- Reduce `--overlap` (try 0.2)

### Poor Results
- Check that annotations are correct
- Ensure images and annotations are aligned
- Try training for more epochs
- Adjust learning rate (try 5e-4 or 2e-3 for Phase 1)

### Slow Training
- Use GPU if available (set `--device cuda`)
- Increase batch size if memory allows
- Reduce tile overlap

## Project Structure

```
.
├── model.py              # Model architecture
├── dataset.py            # Dataset with tiling
├── losses.py             # Loss functions
├── train.py              # Training script
├── evaluate.py           # Evaluation script
├── utils.py              # Utilities
├── test_model.py         # Model testing
├── example_usage.py      # Usage examples
├── requirements.txt      # Dependencies
├── README.md             # Full documentation
└── QUICKSTART.md         # This file
```

## Next Steps

1. **Customize for your use case:**
   - Modify `model.py` to change architecture
   - Adjust `losses.py` for different loss functions
   - Extend `dataset.py` for custom augmentations

2. **Improve performance:**
   - Experiment with different tile sizes and overlaps
   - Try different learning rates and schedules
   - Add more data augmentation

3. **Deploy:**
   - Save the best model checkpoint
   - Create an inference script for your application
   - Optimize for production (quantization, ONNX export, etc.)

## Getting Help

- See `README.md` for detailed documentation
- Check `example_usage.py` for code examples
- Review error messages - they often contain helpful hints

Good luck with your cat detection model! 🐱

