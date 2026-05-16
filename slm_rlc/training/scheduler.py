import math
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


class CosineWarmupScheduler(LambdaLR):
    """
    Scheduler cosine avec warmup linéaire.

    Phase 1 (0 → warmup_steps) : LR monte linéairement de 0 à lr_max.
    Phase 2 (warmup_steps → max_steps) : LR suit une décroissance cosine
        de lr_max vers lr_min.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        max_steps: int,
        lr_max: float,
        lr_min: float = 1e-5,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.lr_max = lr_max
        self.lr_min = lr_min

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            scale = lr_min / lr_max + (1.0 - lr_min / lr_max) * cosine
            return scale

        super().__init__(optimizer, lr_lambda, last_epoch)
