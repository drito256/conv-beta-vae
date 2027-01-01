# -------------------------------------------------------------------------------------------------
# Encoder (encoder.py)
# Author: Hussain Haider
# Contribution: Model architecture
# Description: Convolutional Encoding 3x128x128
# -------------------------------------------------------------------------------------------------
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, latent_dimensions=128, base=32):
        super().__init__()
        widths = [3, base, base * 2, base * 4, base * 8, base * 16]
        layers = []
        for c_in, c_out in zip(widths[:-1], widths[1:]):
            layers += [nn.Conv2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2)]
        self.conv = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(base * 16 * 4 * 4, latent_dimensions)
        self.fc_logvar = nn.Linear(base * 16 * 4 * 4, latent_dimensions)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-30, 20)
