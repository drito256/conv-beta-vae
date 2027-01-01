# -------------------------------------------------------------------------------------------------
# Model training (train.py)
# Author: Annabell Kassar
# Contribution: Implementation of the gridsearch module
# Description: Grid search for the optimal hyperparameter search of BetaVAE
# -------------------------------------------------------------------------------------------------

from itertools import product
from train import train_one_model



class GridSearchRunner():
    
    def __init__(self, learning_rates: list[float], max_epochs: list[int], 
                optimizers: list[str], schedulers:list[str], train_loader, val_loader, **kwargs):
        """Init the given configuration"""
        self.learning_rates = learning_rates
        self.max_epochs = max_epochs
        self.optimizers = optimizers
        self.schedulers = schedulers
        self.val_loader = val_loader
        self.train_loader = train_loader

        self.momenta = kwargs.pop("momentum", [])
        self.T_max = kwargs.pop("T_max", [])
        self.step_sizes = kwargs.pop("step_size", [])
        self.gammas = kwargs.pop("gamma", [])
        self.betas = kwargs.pop("beta", [])

    def check_optimizer(self, optimizer_name: str) -> dict[str, list]:
        """Check for parameters of optimizer"""
        if optimizer_name == "sgd":
            return {"momentum": self.momenta}
        if optimizer_name == "adam":
            return {"momentum": [None]}  # single dummy value so product() keeps running
        raise NotImplementedError(f"Unsupported optimizer: {optimizer_name}")

    def iter_configs(self, optimizer_name: str, scheduler_name: str):
        """Make configurations to iterate over them"""
        optimizer_params = self.check_optimizer(optimizer_name)
        scheduler_params = self.check_scheduler(scheduler_name)

        axes = [("lr", self.param_grid["lr"]), ("max_epochs", self.param_grid["max_epochs"])]
        axes += list(optimizer_params.items()) + list(scheduler_params.items())

        keys = [k for k, _ in axes]
        values = [v for _, v in axes]

        for combo in product(*values):
            config = dict(zip(keys, combo))
            config["optimizer_name"] = optimizer_name
            config["scheduler_name"] = scheduler_name
            yield config

    def check_scheduler(self, scheduler_name: str) -> dict[str, list]:
        """Check for parameters of scheduler"""
        if scheduler_name == "step_lr":
            return {"step_size": self.step_sizes,"gamma": self.gammas,
                    "T_max": [None]}
        if scheduler_name == "cosine_annealing":
            return {"step_size": [None], "gamma": [None], 
                    "T_max": self.T_max_values}
        raise NotImplementedError(f"Unsupported scheduler: {scheduler_name}")


    def run(self):
        results = []

        for optimizer_name in self.optimizers:
            for scheduler_name in self.schedulers:
                for config in self._iter_configs(optimizer_name, scheduler_name):
                    print(
                        f"\n>>> Config: opt={config['optimizer_name']}, "
                        f"sched={config['scheduler_name']}"
                        f"lr={config['lr']}, mom={config['momentum']}, "
                        f"epochs={config['max_epochs']}, T_max={config['T_max']}, "
                        f"gamma={config['gamma']}, step_size={config['step_size']}"
                    )

                    out = train_one_model(train_loader=self.train_loader, val_loader=self.val_loader,
                            verbose=True, **config)
                    results.append(out)

        return results


            
    





