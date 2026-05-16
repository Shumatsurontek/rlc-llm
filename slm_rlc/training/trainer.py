"""Boucle d'entraînement principale."""

import torch
from typing import Optional

from ..model.slm import SLM_RLC
from ..config import SLMConfig
from .loss import compute_loss, LossConfig
from .scheduler import CosineWarmupScheduler
from .checkpoint import save_checkpoint
from ..utils.logging import log_metrics


class Trainer:
    """
    Trainer pour SLM_RLC.

    Gère : forward/backward, gradient accumulation, scheduler,
    checkpointing et logging W&B.
    """

    def __init__(
        self,
        model: SLM_RLC,
        cfg: SLMConfig,
        train_loader,
        eval_loader=None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.cfg = cfg
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.device = device or torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.lr,
            betas=(cfg.training.beta1, cfg.training.beta2),
            weight_decay=cfg.training.weight_decay,
        )

        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_steps=cfg.training.warmup_steps,
            max_steps=cfg.training.max_steps,
            lr_max=cfg.training.lr,
            lr_min=cfg.training.lr_min,
        )

        self.loss_cfg = LossConfig(
            lambda_energy=cfg.training.lambda_energy,
            mu_dissipation=cfg.training.mu_dissipation,
            nu_moe=cfg.training.nu_moe,
        )

        self.step = 0

    def train(self):
        """Boucle d'entraînement principale."""
        self.model.train()
        t = self.cfg.training

        for batch in self.train_loader:
            input_ids = batch["input_ids"].to(self.device)

            # Forward + loss
            with torch.autocast(
                device_type=self.device.type if hasattr(self.device, 'type') else "cpu",
                dtype=torch.bfloat16,
                enabled=(self.device.type != "mps"),
            ):
                total_loss, loss_dict = compute_loss(self.model, input_ids, self.loss_cfg)

            # Backward
            (total_loss / t.grad_accumulation).backward()

            # Gradient accumulation
            if (self.step + 1) % t.grad_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

            if self.step % t.log_every == 0:
                log_metrics({**loss_dict, "lr": self.scheduler.get_last_lr()[0]}, self.step)

            if self.step % t.eval_every == 0 and self.eval_loader is not None:
                self._eval_epoch()

            if self.step % t.save_every == 0 and self.step > 0:
                save_checkpoint(self.model, self.optimizer, self.step, self.cfg)

            self.step += 1
            if self.step >= t.max_steps:
                break

        save_checkpoint(self.model, self.optimizer, self.step, self.cfg, final=True)

    @torch.no_grad()
    def _eval_epoch(self):
        """Évaluation sur l'ensemble de validation."""
        self.model.eval()
        total_ce = 0.0
        n_batches = 0

        for batch in self.eval_loader:
            input_ids = batch["input_ids"].to(self.device)
            _, loss_dict = compute_loss(self.model, input_ids, self.loss_cfg)
            total_ce += loss_dict["loss_ce"]
            n_batches += 1

        avg_ppl = torch.exp(torch.tensor(total_ce / max(n_batches, 1))).item()
        log_metrics({"eval/perplexity": avg_ppl}, self.step)
        print(f"[eval] step={self.step} | PPL={avg_ppl:.2f}")
        self.model.train()
