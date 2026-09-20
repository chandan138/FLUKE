import torch
import torch.nn as nn

class HARMLP(nn.Module):
    def __init__(self, in_features=561, n_classes=6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU()
        )
        self.head = nn.Linear(64, n_classes)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z)
