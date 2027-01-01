
# -------------------------------------------------------------------------------------------------
# Beta-Variational Autoencoder (beta_vae.py)
# Author: 
# Contribution: Model architecture
# Description: Weighted KL-divergence VAE for disentangled latent representations.
# -------------------------------------------------------------------------------------------------
import torch
import torch.nn as nn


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
        z = mu + std * eps
        return z

    def forward(self, x):
        mu, log_var = self.encoder(x)

        # Sample from the latent space
        z = self.reparametrization_trick(mu, log_var)
        output = self.decoder(z)

        return output, mu, log_var


