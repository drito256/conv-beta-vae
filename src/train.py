# -------------------------------------------------------------------------------------------------
# Model training (train.py)
# Author: Annabell Kassar
# Contribution: Conceptionalization of the training loop
# Description: Has the main training loop for the model
# -------------------------------------------------------------------------------------------------

import torch
import torch.nn as nn
from beta_vae import BetaVAE
import math, time, copy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_EVERY = 1 

def hook_forward(module_name, grads, hook_backward):
    def hook(module, args, output):
        """Forward pass hook which attaches backward pass hooks to intermediate tensors"""
        if not torch.is_grad_enabled():
            return
        output.register_hook(hook_backward(module_name, grads))
    return hook

def hook_backward(module_name, grads):
    def hook(grad):
        """Backward pass hook which appends gradients"""
        grads[module_name].append(grad.detach().abs().mean().cpu())
    return hook

def register_gradient_hook(model, hook_forward, hook_backward):
    """Register forward pass hook (which registers a backward hook) to model outputs

    Returns:
        - layers: a dict with keys as layer/module and values as layer/module names
                  e.g. layers[nn.Conv2d] = layer1.0.conv1
        - grads: a list of tuples with module name and tensor output gradient
                 e.g. grads[0] == (layer1.0.conv1, tensor.Torch(...))
    """
    from collections import defaultdict
    layers = dict()
    grads = defaultdict(list)
    for name, layer in model.named_modules():
        # skip containers / wrappers; only hook leaves
        if not any(layer.children()):
            layers[layer] = name
            layer.register_forward_hook(hook_forward(name, grads, hook_backward))
    return layers, grads

def aggregate_grads_epoch(grads_dict):
    """
    Combine all (mean|grad|) scalars collected across the entire epoch
    into a single scalar per layer.
    """
    averaged = []
    for layer_name, vals in grads_dict.items():
        if len(vals) == 0:
            continue
        # vals is a list of 0-D CPU tensors
        avg = torch.stack(vals).mean().item()  # float for easy logging
        averaged.append({"layer": layer_name, "grad": avg})
    return averaged

def make_scheduler(optimizer: torch.optim.Optimizer, name: str = "cosine", **kwargs):
    """Create a PyTorch scheduler"""
    T_max = kwargs.pop("T_max", 100)
    step_size = kwargs.pop("step_size", 2)
    gamma = kwargs.pop("gamma", 0.5)

    match name.strip().lower():
        case "cosine" | "cosine_annealing":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
        case "step" | "step_lr":
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        case _:
            raise ValueError(f"Unknown scheduler: {name!r}")

def make_optimizer(name, params, lr, momentum=0.0):
    """Create a PyTorch optimizer"""
    match name.strip().lower():
        case "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.0)
        case "sgd_momentum" | "momentum" | "sgdm" | "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=momentum)
        case "adam":
            return torch.optim.Adam(params, lr=lr)
        case _:
            raise ValueError(f"Unknown optimizer: {name}")
        
def beta_vae_loss(recon_x, x, mu, log_var, beta=1.0):
    mse = nn.MSELoss(reduction="sum")
    recon_loss = mse(recon_x, x) / x.size(0)
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
    return recon_loss + beta * kl_loss


def train_one_model(train_loader, val_loader, **kwargs):
    """Train our BetaVAE"""

    max_epochs = kwargs.pop("max_epochs", 20)
    lr = kwargs.pop("lr", 10**(-2))
    optimizer_name = kwargs.pop("optimizer_name", "adam")
    momentum = kwargs.pop("momentum", 0.9)
    scheduler_name = kwargs.pop("scheduler_name", None)
    T_max = kwargs.pop("T_max", 100)
    step_size = kwargs.pop("step_size", 2)
    gamma = kwargs.pop("gamma", 0.5)
    beta = kwargs.pop("beta", 1.0)
    verbose = kwargs.pop("verbose", True)

    # TODO: use encoder and decoder here
    encoder = ...
    decoder = ...
    model = BetaVAE(encoder, decoder).to(DEVICE)

    optimizer = make_optimizer(optimizer_name, model.parameters(), lr=lr, momentum=momentum)
    scheduler = make_scheduler(scheduler_name, step_size=step_size, T_max=T_max, gamma=gamma)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "gradients": [],}
    _, grads = register_gradient_hook(model, hook_forward, hook_backward)


    best_state = None
    best_val = math.inf
    t0 = time.time()

    for epoch in range(1, max_epochs + 1):
        # tTraining
        model.train()
        running_train = 0.0
        n_train_batches = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            grads.clear()   # this is only for the gradient tracking

            optimizer.zero_grad()      
            recon_x, mu, log_var = model(xb)
            loss = beta_vae_loss(recon_x, xb, mu, log_var, beta=beta)
            loss.backward()
            optimizer.step() 

            running_train += loss.item()
            n_train_batches += 1

        if scheduler is not None:
            scheduler.step()

        average_grads = aggregate_grads_epoch(grads)

        for k in list(grads.keys()):
            grads[k].clear()

        train_loss = running_train / max(1, n_train_batches)

        # validate
        model.eval()
        running_val = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                recon_x, mu, log_var = model(xb)
                running_val += beta_vae_loss(recon_x, xb, mu, log_var, beta=beta)
                n_val_batches += 1

        val_loss = running_val / max(1, n_val_batches)

        # history tracks variables at each epoch
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["gradients"].append(average_grads)

        # intermediate outputs
        if verbose and (epoch % LOG_EVERY == 0 or epoch == 1 or epoch == max_epochs):
            print(f"[lr={lr:.0e} | epoch {epoch:>3}/{max_epochs}] "
                  f"train={train_loss:.6f}  val={val_loss:.6f}")

        # track best (by val)
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.time() - t0

    # restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    
    result = {
        "batch_size_train": n_train_batches,
        "lr": lr,
        "max_epochs": max_epochs,
        "optimizer": optimizer_name,
        "scheduler": scheduler_name,
        "T_max": T_max,
        "step_size": step_size,
        "gamma": gamma, 
        "momentum": float(momentum),
        "best_val_loss": float(best_val),
        "final_train_loss": float(history["train_loss"][-1]),
        "final_val_loss": float(history["val_loss"][-1]),
        "n_epochs_ran": max_epochs,
        "history": history,
        "train_time_sec": elapsed,
        "model": model
    }

    print(result)
    return result


