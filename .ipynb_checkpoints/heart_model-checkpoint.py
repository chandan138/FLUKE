import torch
import torch.nn as nn

class HeartMLP(nn.Module):
    def __init__(self, in_features=18, n_classes=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.head = nn.Linear(16, n_classes)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z)