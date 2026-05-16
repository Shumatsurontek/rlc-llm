"""Logging W&B offline + stdout."""

import sys
from typing import Optional, Any


_wandb_run = None


def setup_wandb(cfg, run_name: Optional[str] = None):
    """
    Initialise W&B (mode offline si cfg.training.wandb_offline=True).

    Args:
        cfg: SLMConfig
        run_name: nom du run (optionnel)
    """
    global _wandb_run
    try:
        import wandb
        mode = "offline" if cfg.training.wandb_offline else "online"
        _wandb_run = wandb.init(
            project=cfg.training.wandb_project,
            name=run_name,
            mode=mode,
            config={
                "model": cfg.model.__dict__ if hasattr(cfg.model, '__dict__') else {},
                "training": cfg.training.__dict__ if hasattr(cfg.training, '__dict__') else {},
            },
        )
        print(f"[wandb] Initialisé en mode {mode} (project={cfg.training.wandb_project})")
    except ImportError:
        print("[wandb] Non disponible — logging stdout uniquement.")
    except Exception as e:
        print(f"[wandb] Erreur init : {e} — logging stdout uniquement.")


def log_metrics(metrics: dict[str, Any], step: int):
    """
    Log les métriques vers W&B et/ou stdout.

    Args:
        metrics: dict de métriques
        step: step d'entraînement courant
    """
    # Stdout (toujours)
    parts = [f"step={step}"] + [f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                 for k, v in metrics.items()]
    print(" | ".join(parts), flush=True)

    # W&B si disponible
    if _wandb_run is not None:
        try:
            import wandb
            wandb.log(metrics, step=step)
        except Exception:
            pass
