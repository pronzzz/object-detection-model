"""
Cat Detection Model: VGG-16 Backbone + FPN + Dual Heads (Heatmap & Regression)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FeaturePyramidNetwork(nn.Module):
    """Simple Feature Pyramid Network for multi-scale feature aggregation"""
    
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.smooth_convs = nn.ModuleList()
        
        for in_channels in in_channels_list:
            lateral = nn.Conv2d(in_channels, out_channels, 1)
            smooth = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.lateral_convs.append(lateral)
            self.smooth_convs.append(smooth)
    
    def forward(self, features):
        """
        Args:
            features: List of feature maps from different levels
        Returns:
            List of FPN feature maps
        """
        laterals = [lateral(feat) for lateral, feat in zip(self.lateral_convs, features)]
        
        # Top-down pathway
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1], size=laterals[i].shape[2:], mode='nearest'
            )
        
        # Smooth
        outs = [smooth(lat) for smooth, lat in zip(self.smooth_convs, laterals)]
        return outs


class CatDetector(nn.Module):
    """
    Cat Detection Model with VGG-16 backbone, FPN, and dual heads:
    - Heatmap head for coarse localization
    - Regression head for precise bounding box coordinates
    """
    
    def __init__(self, num_classes=1, pretrained=True):
        super().__init__()
        
        # Load pre-trained VGG-16
        vgg = models.vgg16(pretrained=pretrained)
        features = list(vgg.features.children())
        
        # Split VGG into stages for FPN
        # Stage 3: after conv3_3 (relu 16)
        # Stage 4: after conv4_3 (relu 23)
        # Stage 5: after conv5_3 (relu 30)
        self.stage3 = nn.Sequential(*features[:17])  # Up to conv3_3
        self.stage4 = nn.Sequential(*features[17:24])  # conv4_1 to conv4_3
        self.stage5 = nn.Sequential(*features[24:30])  # conv5_1 to conv5_3
        
        # FPN
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[256, 512, 512],
            out_channels=256
        )
        
        # Heatmap head (classification)
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
            nn.Sigmoid()
        )
        
        # Regression head (bounding box coordinates)
        self.reg_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 4)  # x_min, y_min, x_max, y_max (normalized to [0,1])
        )
        
        # Initialize heads
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights for the heads"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
        Returns:
            heatmap: Probability heatmap (B, 1, H', W')
            bbox: Bounding box predictions (B, 4) normalized to [0,1]
        """
        # Extract multi-scale features
        c3 = self.stage3(x)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)
        
        # Build FPN
        fpn_features = self.fpn([c3, c4, c5])
        
        # Use the highest resolution FPN feature (from c3)
        p3 = fpn_features[0]
        
        # Heatmap prediction
        heatmap = self.heatmap_head(p3)
        
        # Bounding box regression (use p4 for better semantic features)
        p4 = fpn_features[1]
        bbox = self.reg_head(p4)
        
        # Ensure bbox coordinates are in [0, 1]
        bbox = torch.sigmoid(bbox)
        
        return heatmap, bbox
    
    def freeze_backbone(self):
        """Freeze VGG backbone for fine-tuning"""
        for param in self.stage3.parameters():
            param.requires_grad = False
        for param in self.stage4.parameters():
            param.requires_grad = False
        for param in self.stage5.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze VGG backbone"""
        for param in self.stage3.parameters():
            param.requires_grad = True
        for param in self.stage4.parameters():
            param.requires_grad = True
        for param in self.stage5.parameters():
            param.requires_grad = True

