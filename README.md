# Cat Detection Model

A deep learning-based object detection system for cat detection using VGG-16 backbone with Feature Pyramid Network (FPN) and dual heads for heatmap generation and bounding box regression.

## Features

- **VGG-16 Backbone**: Pre-trained VGG-16 as feature extractor
- **Feature Pyramid Network (FPN)**: Multi-scale feature aggregation for better detection of objects at different scales
- **Dual Heads**: 
  - Heatmap head for coarse localization
  - Regression head for precise bounding box coordinates
- **IoU-based Loss**: Generalized IoU (GIoU) loss for better bounding box regression
- **Dynamic Tiling**: Context-aware image tiling with overlap to handle large images
- **Progressive Fine-tuning**: Two-phase training (heads only → full fine-tuning)

## Project Structure

```
.
├── model.py           # Model architecture (VGG-16 + FPN + heads)
├── dataset.py         # Dataset class with tiling
├── losses.py          # Loss functions (GIoU, Focal IoU)
├── train.py           # Training script
├── evaluate.py        # Evaluation script
├── utils.py           # Utility functions
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## Installation

1. Clone the repository or ensure all files are in your project directory.

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Preparation

### Option 1: Download COCO Dataset (Recommended)

The easiest way to get started is to download the COCO dataset, which includes cat annotations:

```bash
# Install pycocotools first (required for COCO)
pip install pycocotools

# On Windows, you may need:
pip install pycocotools-windows

# Or use conda:
conda install -c conda-forge pycocotools

# Download COCO dataset (100 images with cats)
python download_dataset.py --dataset coco --max-images 100 --dataset-type val2017
```

This will:
- Download images from COCO validation set
- Extract cat annotations
- Create `annotations.json` in the correct format
- Organize everything in `./data/` directory

**Full command options:**
```bash
python download_dataset.py \
    --dataset coco \
    --output-dir ./data \
    --dataset-type val2017 \
    --category cat \
    --max-images 100
```

### Option 2: Manual Annotation Format

If you have your own images, create a JSON file with annotations in this format:

```json
[
  {
    "img_path": "image1.jpg",
    "bboxes": [[x_min, y_min, x_max, y_max], ...]
  },
  {
    "img_path": "image2.jpg",
    "bboxes": [[x_min, y_min, x_max, y_max], ...]
  }
]
```

Where `bboxes` are in pixel coordinates (absolute values, not normalized).

### Option 3: Create Annotations Template

For existing images, create a template and annotate manually:

```python
from utils import create_sample_annotations
create_sample_annotations('annotations.json', num_samples=10)
```

Or use the alternative script:
```bash
python prepare_dataset_alternative.py --create-annotations --images-dir ./my_images
```

Then edit the file with your actual bounding boxes using annotation tools like:
- [LabelImg](https://github.com/tzutalin/labelImg)
- [CVAT](https://cvat.org/)
- [Roboflow](https://roboflow.com/)

## Training

### Phase 1: Train Heads Only (Recommended First Step)

Freeze the VGG-16 backbone and train only the FPN and heads:

```bash
python train.py \
    --data-dir ./data/images \
    --annotations ./data/annotations.json \
    --output-dir ./checkpoints \
    --batch-size 8 \
    --epochs 20 \
    --lr 1e-3 \
    --tile-size 224 \
    --overlap 0.3 \
    --phase 1
```

### Phase 2: Full Fine-tuning

Unfreeze the backbone and fine-tune the entire model with a lower learning rate:

```bash
python train.py \
    --data-dir ./data/images \
    --annotations ./data/annotations.json \
    --output-dir ./checkpoints \
    --batch-size 8 \
    --epochs 10 \
    --lr 1e-4 \
    --tile-size 224 \
    --overlap 0.3 \
    --phase 2 \
    --resume ./checkpoints/checkpoint_best.pth
```

### Training Arguments

- `--data-dir`: Directory containing images
- `--annotations`: Path to annotations JSON file
- `--output-dir`: Directory to save checkpoints (default: `./checkpoints`)
- `--batch-size`: Batch size (default: 8)
- `--epochs`: Number of training epochs (default: 30)
- `--lr`: Learning rate (default: 1e-3)
- `--momentum`: SGD momentum (default: 0.9)
- `--tile-size`: Size of image tiles (default: 224)
- `--overlap`: Overlap ratio between tiles, 0.0 to 1.0 (default: 0.3)
- `--val-split`: Validation split ratio (default: 0.2)
- `--phase`: Training phase: 1 for heads only, 2 for full fine-tuning (default: 1)
- `--resume`: Path to checkpoint to resume from (optional)
- `--device`: Device to use: 'cuda' or 'cpu' (default: 'cuda')

## Evaluation

Evaluate your trained model:

```bash
python evaluate.py \
    --checkpoint ./checkpoints/checkpoint_best.pth \
    --data-dir ./data/images \
    --annotations ./data/annotations.json \
    --batch-size 8 \
    --save-vis \
    --vis-dir ./visualizations \
    --num-vis 20
```

### Evaluation Metrics

The evaluation script computes:
- **Mean IoU**: Average Intersection over Union
- **Median IoU**: Median IoU value
- **IoU Accuracy**: Percentage of predictions with IoU >= threshold (0.5, 0.7, 0.9)
- **Mean MAE**: Mean Absolute Error of bounding box coordinates
- **Heatmap Accuracy**: Classification accuracy of heatmap predictions

### Evaluation Arguments

- `--checkpoint`: Path to model checkpoint
- `--data-dir`: Directory containing images
- `--annotations`: Path to annotations JSON file
- `--batch-size`: Batch size (default: 8)
- `--tile-size`: Tile size (should match training) (default: 224)
- `--overlap`: Tile overlap (should match training) (default: 0.3)
- `--save-vis`: Save visualization images
- `--vis-dir`: Directory for visualizations (default: `./visualizations`)
- `--num-vis`: Number of visualizations to save (default: 20)
- `--device`: Device to use (default: 'cuda')

## Model Architecture

### Backbone
- Pre-trained VGG-16 (ImageNet weights)
- Split into 3 stages for FPN

### Feature Pyramid Network
- Multi-scale feature aggregation
- Lateral connections and top-down pathway
- Outputs features at different scales

### Heads
1. **Heatmap Head**: 
   - 3x3 conv → 1x1 conv → Sigmoid
   - Outputs probability heatmap for object presence

2. **Regression Head**:
   - AdaptiveAvgPool2d → Flatten → FC layers
   - Outputs 4 values: [x_min, y_min, x_max, y_max] normalized to [0, 1]

## Loss Functions

- **Heatmap Loss**: Binary Cross-Entropy (BCE)
- **Bounding Box Loss**: Generalized IoU (GIoU) loss

The combined loss is:
```
Total Loss = heatmap_weight * BCE(heatmap) + bbox_weight * GIoU(bboxes)
```

## Tips and Best Practices

1. **Start with Phase 1**: Always start by training only the heads with frozen backbone. This is faster and more stable.

2. **Tile Size**: Use 224x224 or 256x256 tiles. Smaller tiles capture more detail but require more computation.

3. **Overlap**: 30-50% overlap helps reduce edge artifacts. Higher overlap = better coverage but more tiles.

4. **Learning Rate**: 
   - Phase 1: 1e-3 to 1e-2
   - Phase 2: 1e-4 to 1e-5 (10x lower)

5. **Data Augmentation**: The training script includes color jitter and horizontal flips. You can extend this in `train.py`.

6. **Batch Size**: Adjust based on GPU memory. Smaller batch sizes may require lower learning rates.

7. **Validation**: Monitor validation loss. If it stops decreasing, reduce learning rate or stop training.

## Troubleshooting

### Out of Memory Errors
- Reduce batch size
- Reduce tile size
- Reduce overlap ratio

### Poor Performance
- Ensure annotations are accurate
- Check that images and annotations are properly aligned
- Try increasing overlap ratio
- Train for more epochs
- Adjust learning rate

### Slow Training
- Use GPU if available
- Increase batch size (if memory allows)
- Reduce tile overlap
- Use fewer data augmentation transforms

## License

This project is provided as-is for educational and research purposes.

## References

- VGG-16: Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition" (ICLR 2015)
- Feature Pyramid Networks: Lin et al., "Feature Pyramid Networks for Object Detection" (CVPR 2017)
- Generalized IoU: Rezatofighi et al., "Generalized Intersection over Union" (CVPR 2019)

## Model Performance

Sample performance metrics based on a preliminary training run:

| Metric | Value |
|--------|-------|
| Mean IoU | 0.0000 |
| Heatmap Accuracy | 1.0000 |
| Mean MAE | 0.4247 |
| Validation Loss | 0.9945 |

*Note: These results are from a short training run (5 epochs) on a small subset of data (20 images). For production results, train on the full dataset for 50+ epochs.*

### Visualizations

Sample prediction showing bounding box regression (Green: Predicted, Red: Target):

![Model Prediction](visualizations/pred_0000_iou_0.000.png)

