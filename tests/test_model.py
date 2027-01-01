import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from beta_vae import BetaVAE, beta_vae_loss
from decoder import Decoder
from encoder import Encoder


def build(latent_dimensions=16, base=8):
    return BetaVAE(Encoder(latent_dimensions, base), Decoder(latent_dimensions, base))


def images(n):
    return torch.rand(n, 3, 128, 128) * 2 - 1


def test_shapes():
    m = build()
    x_hat, mu, log_var = m(images(4))
    assert x_hat.shape == (4, 3, 128, 128)
    assert x_hat.min() >= -1 and x_hat.max() <= 1
    assert mu.shape == log_var.shape == (4, 16)
    assert m.sample(5).shape == (5, 3, 128, 128)
    assert m.reconstruct(images(2)).shape == (2, 3, 128, 128)


def test_kl_is_zero_when_posterior_equals_prior():
    x = images(2)
    assert beta_vae_loss(x, x, torch.zeros(2, 4), torch.zeros(2, 4), beta=5).item() == 0.0


def test_beta_weights_the_kl_term():
    x = images(2)
    assert beta_vae_loss(x, x, torch.ones(2, 4), torch.zeros(2, 4), beta=10).item() == 20.0


def test_gradients_reach_every_parameter():
    m = build()
    x = images(4)
    x_hat, mu, log_var = m(x)
    beta_vae_loss(x_hat, x, mu, log_var, beta=4).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
