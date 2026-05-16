"""Sauvegarde et chargement de checkpoints au format SafeTensors."""

import json
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import save_file, load_file


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg,
    final: bool = False,
) -> Path:
    """
    Sauvegarde le modèle en SafeTensors + métadonnées JSON.

    Args:
        model: SLM_RLC
        optimizer: optimiseur courant
        step: step d'entraînement
        cfg: SLMConfig
        final: si True, nomme le fichier 'final' sinon 'step_{step}'

    Returns:
        chemin vers le fichier sauvegardé
    """
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tag = "final" if final else f"step_{step:07d}"
    model_path = ckpt_dir / f"{tag}.safetensors"
    meta_path  = ckpt_dir / f"{tag}_meta.json"
    optim_path = ckpt_dir / f"{tag}_optimizer.pt"

    # Sauvegarde modèle en SafeTensors
    tensors = {k: v.contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(tensors, model_path)

    # Sauvegarde optimizer (PyTorch natif — pas supporté par SafeTensors)
    torch.save(optimizer.state_dict(), optim_path)

    # Métadonnées
    meta = {
        "step": step,
        "final": final,
        "model_config": cfg.model.__dict__ if hasattr(cfg.model, '__dict__') else str(cfg.model),
        "n_parameters": model.num_parameters() if hasattr(model, 'num_parameters') else None,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"[checkpoint] Sauvegarde → {model_path}")
    return model_path


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Charge un checkpoint SafeTensors dans le modèle.

    Args:
        model: modèle à remplir
        checkpoint_path: chemin vers le .safetensors
        optimizer: si fourni, restaure aussi l'optimizer
        device: device cible

    Returns:
        métadonnées du checkpoint
    """
    path = Path(checkpoint_path)
    assert path.exists(), f"Checkpoint introuvable : {path}"

    # Chargement modèle
    state_dict = load_file(str(path), device=str(device) if device else "cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[checkpoint] Clés manquantes : {missing}")
    if unexpected:
        print(f"[checkpoint] Clés inattendues : {unexpected}")

    # Chargement optimizer si demandé
    meta = {}
    optim_path = path.with_name(path.stem + "_optimizer.pt")
    if optimizer is not None and optim_path.exists():
        optimizer.load_state_dict(torch.load(optim_path, map_location="cpu"))

    # Métadonnées
    meta_path = path.with_name(path.stem + "_meta.json")
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)

    print(f"[checkpoint] Chargé depuis {path} (step={meta.get('step', '?')})")
    return meta
