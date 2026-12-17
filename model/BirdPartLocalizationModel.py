import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader
from data.part_schema import PartSchema

#import ot  # Python Optimal Transport (pip install POT)

class BirdPartLocalizationModel(nn.Module):
    def __init__(self, num_parts=10, schema: PartSchema | None = None, pretrained=True):
        super().__init__()
        if schema is not None:
            if num_parts != 10 and num_parts != schema.num_parts:
                raise ValueError("num_parts must match schema.num_parts")
            num_parts = schema.num_parts
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(512, num_parts * 3)  # Predicts (x, y, visibility) per part
        self.num_parts = num_parts
        self.schema = schema

    def forward(self, x):
        out = self.backbone(x)  # Output: (batch_size, num_parts * 3)
        coords = out[:, :self.num_parts * 2]  # First 2*num_parts are (x, y)
        visibility = torch.sigmoid(out[:, self.num_parts * 2:])  # Last num_parts are visibility scores (0-1)
        return coords, visibility


