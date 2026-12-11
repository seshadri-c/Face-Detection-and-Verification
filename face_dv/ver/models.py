import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class EmbedNet(nn.Module):
    """Small conv/BN/ReLU net (same flavour as the 2020 base network: 3x3 kernels, filters growing 16->..)
    on 112x92 grayscale; global average pooling instead of a 4096-d dense layer (280 training images)."""

    def __init__(self, dim=128, widths=(16, 32, 64, 96, 128), sigmoid_out=False, input_scale=1.0, dropout=0.0):
        super().__init__()
        self.input_scale = input_scale
        self.widths = tuple(widths)
        self.drop = nn.Dropout(dropout)
        layers, c = [], 1
        for w in widths:
            layers.append(conv_block(c, w)); c = w
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(c, dim)
        self.sigmoid_out = sigmoid_out
        self.dim = dim

    def forward(self, x):
        x = (x.float() / 255.0 - 0.5) / 0.25
        if self.input_scale != 1.0:
            x = F.interpolate(x, scale_factor=self.input_scale, mode='area')
        z = self.fc(self.drop(F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)))
        return torch.sigmoid(z) if self.sigmoid_out else F.normalize(z, dim=1)


class PairHead(nn.Module):
    """Original-style verification head: |e1-e2| -> Linear -> same/different logit."""

    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, e1, e2):
        return self.fc((e1 - e2).abs()).squeeze(-1)
