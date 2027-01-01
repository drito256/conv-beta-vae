# -------------------------------------------------------------------------------------------------
# Decoder (decoder.py)
# Author: Hussain Haider
# Contribution: Model architecture
# Description: Convolution Decoder Latent code z -> 3x128x128
# -------------------------------------------------------------------------------------------------
import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self, latent_dimensions=128, base=32):
        super().__init__()
        self.latent_dimensions = latent_dimensions
        self.top_width = base * 16
        self.fc = nn.Linear(latent_dimensions, self.top_width * 4 * 4)
        widths = [base * 16, base * 8, base * 4, base * 2, base]
        layers = []
        for c_in, c_out in zip(widths[:-1], widths[1:]):
            layers += [nn.ConvTranspose2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.ReLU()]
        layers += [nn.ConvTranspose2d(base, 3, 4, 2, 1), nn.Tanh()]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, self.top_width, 4, 4))
