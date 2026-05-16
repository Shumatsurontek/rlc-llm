#!/usr/bin/env python3
"""
Entrypoint d'évaluation du SLM-RLC.
Usage : python scripts/eval.py --checkpoint checkpoints/v1/final.safetensors \\
            --config configs/v1_50m.yaml --dataset data/wikitext-103/test.txt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from omegaconf import OmegaConf

from slm_rlc.config import SLMConfig, ModelConfig, TrainingConfig, DataConfig
from slm_rlc.model.slm import SLM_RLC
from slm_rlc.training.checkpoint import load_checkpoint
from slm_rlc.eval.perplexity import compute_perplexity
from slm_rlc.utils.mlx_utils import get_device


def dict_to_config(d: dict) -> SLMConfig:
    model_cfg  = ModelConfig(**d.get("model", {}))
    train_cfg  = TrainingConfig(**d.get("training", {}))
    data_cfg   = DataConfig(**d.get("data", {}))
    return SLMConfig(model=model_cfg, training=train_cfg, data=data_cfg)


def main():
    parser = argparse.ArgumentParser(description="Évaluation SLM-RLC")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config",     type=str, required=True)
    parser.add_argument("--dataset",    type=str, default=None, help="Fichier texte d'évaluation")
    parser.add_argument("--seq_length", type=int, default=512)
    parser.add_argument("--stride",     type=int, default=256)
    parser.add_argument("--max_batches", type=int, default=None)
    args = parser.parse_args()

    cfg_dict = OmegaConf.load(args.config)
    cfg = dict_to_config(OmegaConf.to_object(cfg_dict))

    device = get_device()
    model = SLM_RLC(cfg.model).to(device)
    load_checkpoint(model, args.checkpoint, device=device)
    model.eval()

    if args.dataset:
        from slm_rlc.data.tokenizer import SentencePieceTokenizer
        tokenizer = SentencePieceTokenizer(cfg.data.tokenizer_path)
        ppl = compute_perplexity(
            model, args.dataset, tokenizer,
            seq_length=args.seq_length,
            stride=args.stride,
            device=device,
            max_batches=args.max_batches,
        )
        print(f"Perplexité : {ppl:.2f}")
    else:
        print("Aucun dataset spécifié — utilisez --dataset pour évaluer la PPL.")


if __name__ == "__main__":
    main()
