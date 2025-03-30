import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader

#import ot  # Python Optimal Transport (pip install POT)

class BirdPartLocalizationModel(nn.Module):
    def __init__(self, num_parts=10):
        super().__init__()
        self.backbone = models.resnet18(pretrained=True)
        self.backbone.fc = nn.Linear(512, num_parts * 3)  # Predicts (x, y, visibility) per part
        self.num_parts = num_parts

    def forward(self, x):
        out = self.backbone(x)  # Output: (batch_size, num_parts * 3)
        coords = out[:, :self.num_parts * 2]  # First 2*num_parts are (x, y)
        visibility = torch.sigmoid(out[:, self.num_parts * 2:])  # Last num_parts are visibility scores (0-1)
        return coords, visibility


