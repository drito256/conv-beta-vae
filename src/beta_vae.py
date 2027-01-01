# -------------------------------------------------------------------------------------------------
# Beta-Variational Autoencoder (beta_vae.py)
# Author: Hussain Haider
# Contribution: Model architecture
# Description: Weighted KL-divergence VAE for disentangled latent representations.
# -------------------------------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F


class BetaVAE(nn.Module):

    def __init__(self, encoder, decoder):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def reparametrization_trick(self, mu, log_var):
        """ Sample z ~ N(mean, exp(logvar)) with gradients flowing through mean/logvar.

        See https://www.geeksforgeeks.org/deep-learning/reparameterization-trick/
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = self.reparametrization_trick(mu, log_var)
        return self.decoder(z), mu, log_var

    @torch.no_grad()
    def reconstruct(self, x):
        was_training = self.training
        self.eval()
        out = self.decoder(self.encoder(x)[0])
        self.train(was_training)
        return out

    @torch.no_grad()
    def sample(self, n):
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        out = self.decoder(torch.randn(n, self.decoder.latent_dimensions, device=device))
        self.train(was_training)
        return out


def beta_vae_loss(recon_x, x, mu, log_var, beta=1.0):
    recon_loss = F.mse_loss(recon_x, x, reduction="sum") / x.size(0)
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
    return recon_loss + beta * kl_loss


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
