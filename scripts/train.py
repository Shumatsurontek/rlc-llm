#!/usr/bin/env python3
"""
Entrypoint d'entraînement du SLM-RLC.
Usage : python scripts/train.py --config configs/v1_50m.yaml [overrides]

Exemples :
    python scripts/train.py --config configs/v1_50m.yaml
    python scripts/train.py --config configs/v1_50m.yaml training.lr=5e-4
"""

import argparse
import sys
from pathlib import Path

# Permet d'importer slm_rlc sans installation
sys.path.insert(0, str(Path(__file__).parent.parent))


from dotenv import load_dotenv
load_dotenv()

import torch
from omegaconf import OmegaConf

from slm_rlc.config import SLMConfig, ModelConfig, TrainingConfig, DataConfig
from slm_rlc.model.slm import SLM_RLC
from slm_rlc.training.trainer import Trainer
from slm_rlc.utils.mlx_utils import get_device, set_seed
from slm_rlc.utils.logging import setup_wandb


def dict_to_config(d: dict) -> SLMConfig:
    """Convertit un dict OmegaConf en SLMConfig."""
    model_cfg  = ModelConfig(**d.get("model", {}))
    train_cfg  = TrainingConfig(**d.get("training", {}))
    data_cfg   = DataConfig(**d.get("data", {}))
    return SLMConfig(model=model_cfg, training=train_cfg, data=data_cfg)


def main():
    parser = argparse.ArgumentParser(description="Entraînement SLM-RLC")
    parser.add_argument("--config", type=str, required=True, help="Chemin vers le YAML de config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint SafeTensors à reprendre")
    args, overrides = parser.parse_known_args()

    # Chargement config
    cfg_dict = OmegaConf.load(args.config)
    if overrides:
        cfg_dict = OmegaConf.merge(cfg_dict, OmegaConf.from_dotlist(overrides))
    cfg = dict_to_config(OmegaConf.to_object(cfg_dict))

    # Reproductibilité
    set_seed(args.seed)

    # Device
    device = get_device()

    # Modèle
    model = SLM_RLC(cfg.model).to(device)
    n_params = model.num_parameters() / 1e6
    print(f"[model] Paramètres : {n_params:.1f}M")
    print(f"[model] d_model={cfg.model.d_model} | n_layers={cfg.model.n_layers} | "
          f"d_state={cfg.model.d_state} | n_experts={cfg.model.n_experts}")

    # Reprise si demandée
    if args.resume:
        from slm_rlc.training.checkpoint import load_checkpoint
        load_checkpoint(model, args.resume, device=device)

    # W&B
    setup_wandb(cfg)

    # Données
    # Note : nécessite un tokenizer entraîné + dataset téléchargé
    # Pour un smoke test, remplacez build_dataloader par un DataLoader de test
    try:
        from slm_rlc.data.dataset import build_dataloader
        train_loader = build_dataloader(cfg.data, split="train")
        eval_loader  = build_dataloader(cfg.data, split="eval")
    except Exception as e:
        print(f"[data] Erreur chargement données : {e}")
        print("[data] Démarrage avec données synthétiques pour smoke test.")
        train_loader = _synthetic_loader(cfg)
        eval_loader  = None

    # Trainer
    trainer = Trainer(model, cfg, train_loader, eval_loader, device=device)
    trainer.train()


def _synthetic_loader(cfg):
    """DataLoader synthétique pour smoke test (pas de vraies données)."""
    import random
    class SyntheticDataset(torch.utils.data.IterableDataset):
        def __iter__(self):
            for _ in range(10_000):
                ids = [random.randint(0, cfg.model.vocab_size - 1)
                       for _ in range(cfg.training.seq_length + 1)]
                yield {"input_ids": ids}

    from slm_rlc.data.collator import DataCollator
    collator = DataCollator(max_seq_len=cfg.training.seq_length + 1)
    return torch.utils.data.DataLoader(
        SyntheticDataset(),
        batch_size=cfg.training.batch_size,
        collate_fn=collator,
    )


if __name__ == "__main__":
    main()
