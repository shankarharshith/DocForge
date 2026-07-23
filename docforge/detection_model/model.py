import torch
import torch.nn as nn
import torchvision.models as models

class DocForgeDetector(nn.Module):
    def __init__(self, backbone_name="resnet18", pretrained=True):
        super(DocForgeDetector, self).__init__()
        
        # Load backbone
        if backbone_name == "resnet18":
            # Using weights parameter since pretrained is deprecated in newer torchvision versions
            try:
                weights = models.ResNet18_Weights.DEFAULT if pretrained else None
                self.backbone = models.resnet18(weights=weights)
            except AttributeError:
                self.backbone = models.resnet18(pretrained=pretrained)
                
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity() # Remove default classification head
        elif backbone_name == "mobilenet_v3":
            try:
                weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
                self.backbone = models.mobilenet_v3_small(weights=weights)
            except AttributeError:
                self.backbone = models.mobilenet_v3_small(pretrained=pretrained)
                
            in_features = self.backbone.classifier[0].in_features
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
            
        # Classification Head: 4 classes (authentic, copy_move, spliced, font_mismatch)
        self.class_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4)
        )
        
        # Bounding Box Head: 4 normalized coordinates (x1, y1, x2, y2)
        self.bbox_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
            nn.Sigmoid() # Restrict to [0, 1] range
        )
        
    def forward(self, x):
        features = self.backbone(x)
        logits = self.class_head(features)
        bbox = self.bbox_head(features)
        return logits, bbox

if __name__ == "__main__":
    # Quick sanity check
    model = DocForgeDetector(backbone_name="resnet18", pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    logits, bbox = model(x)
    print("Logits shape:", logits.shape) # Expected: [2, 4]
    print("Bbox shape:", bbox.shape)     # Expected: [2, 4]
