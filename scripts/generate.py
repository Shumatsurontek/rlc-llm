#!/usr/bin/env python3
"""
Inférence interactive SLM-RLC.
Usage : python scripts/generate.py \\
    --checkpoint checkpoints/v1/final.safetensors \\
    --config configs/v1_50m.yaml \\
    --prompt "Le modèle de langage résonant" \\
    --max_tokens 200 \\
    --temperature 0.8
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
from slm_rlc.utils.mlx_utils import get_device


def dict_to_config(d: dict) -> SLMConfig:
    model_cfg  = ModelConfig(**d.get("model", {}))
    train_cfg  = TrainingConfig(**d.get("training", {}))
    data_cfg   = DataConfig(**d.get("data", {}))
    return SLMConfig(model=model_cfg, training=train_cfg, data=data_cfg)


def main():
    parser = argparse.ArgumentParser(description="Inférence SLM-RLC")
    parser.add_argument("--checkpoint",  type=str, required=True)
    parser.add_argument("--config",      type=str, required=True)
    parser.add_argument("--prompt",      type=str, default="Le modèle de langage résonant")
    parser.add_argument("--max_tokens",  type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k",       type=int, default=50)
    parser.add_argument("--top_p",       type=float, default=0.9)
    parser.add_argument("--interactive", action="store_true",
                        help="Mode interactif (boucle REPL)")
    args = parser.parse_args()

    cfg_dict = OmegaConf.load(args.config)
    cfg = dict_to_config(OmegaConf.to_object(cfg_dict))

    device = get_device()
    model = SLM_RLC(cfg.model).to(device)
    load_checkpoint(model, args.checkpoint, device=device)

    from slm_rlc.data.tokenizer import SentencePieceTokenizer
    tokenizer = SentencePieceTokenizer(cfg.data.tokenizer_path)

    def generate_text(prompt: str) -> str:
        ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            ids_t,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        return tokenizer.decode(out_ids[0].tolist())

    if args.interactive:
        print("Mode interactif — entrez votre prompt (Ctrl+C pour quitter)\n")
        while True:
            try:
                prompt = input(">>> ")
                if not prompt.strip():
                    continue
                print(generate_text(prompt))
                print()
            except KeyboardInterrupt:
                print("\nAu revoir.")
                break
    else:
        print(f"Prompt : {args.prompt}\n")
        result = generate_text(args.prompt)
        print(result)


if __name__ == "__main__":
    main()
