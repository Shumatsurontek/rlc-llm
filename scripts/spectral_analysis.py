#!/usr/bin/env python3
"""
Analyse spectrale des états latents du SLM-RLC.
Usage : python scripts/spectral_analysis.py \\
    --checkpoint checkpoints/v1/final.safetensors \\
    --config configs/v1_50m.yaml \\
    --text "Le modèle de langage résonant capture les dépendances longues." \\
    --layer -1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from omegaconf import OmegaConf

from slm_rlc.config import ModelConfig, TrainingConfig, DataConfig, SLMConfig
from slm_rlc.model.slm import SLM_RLC
from slm_rlc.training.checkpoint import load_checkpoint
from slm_rlc.eval.spectral import analyze_state_spectrum
from slm_rlc.utils.mlx_utils import get_device


def dict_to_config(d: dict) -> SLMConfig:
    model_cfg = ModelConfig(**d.get("model", {}))
    train_cfg = TrainingConfig(**d.get("training", {}))
    data_cfg  = DataConfig(**d.get("data", {}))
    return SLMConfig(model=model_cfg, training=train_cfg, data=data_cfg)


def main():
    parser = argparse.ArgumentParser(description="Analyse spectrale SLM-RLC")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config",     type=str, required=True)
    parser.add_argument("--text",       type=str,
                        default="Le modèle de langage résonant capture les dépendances longues.")
    parser.add_argument("--layer",      type=int, default=-1, help="Index du bloc HRB à analyser")
    parser.add_argument("--no_plot",    action="store_true")
    parser.add_argument("--save",       type=str, default=None, help="Chemin de sauvegarde figure")
    args = parser.parse_args()

    cfg_dict = OmegaConf.load(args.config)
    cfg = dict_to_config(OmegaConf.to_object(cfg_dict))

    device = get_device()
    model = SLM_RLC(cfg.model).to(device)
    load_checkpoint(model, args.checkpoint, device=device)

    from slm_rlc.data.tokenizer import SentencePieceTokenizer
    tokenizer = SentencePieceTokenizer(cfg.data.tokenizer_path)

    ids = tokenizer.encode(args.text, add_bos=True, add_eos=False)
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)

    result = analyze_state_spectrum(
        model, ids_t,
        layer_idx=args.layer,
        plot=not args.no_plot,
        save_path=args.save,
    )

    if result:
        print(f"Fréquences dominantes : {result['dominant_frequencies']}")
        print(f"Spectre shape : {result['full_spectrum'].shape}")


if __name__ == "__main__":
    main()
