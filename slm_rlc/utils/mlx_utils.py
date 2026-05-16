"""Helpers Apple Silicon / MLX."""

import torch
from typing import Optional


def is_mlx_available() -> bool:
    """Retourne True si MLX est disponible et on tourne sur Apple Silicon."""
    try:
        import mlx.core as mx
        return mx.metal.is_available()
    except ImportError:
        return False


def is_mps_available() -> bool:
    """Retourne True si MPS (Metal Performance Shaders) PyTorch est disponible."""
    return torch.backends.mps.is_available()


def get_device(prefer_mlx: bool = False) -> torch.device:
    """
    Retourne le meilleur device disponible pour l'entraînement.

    Priorité : MPS (Apple Silicon) > CPU
    (MLX est géré séparément via mlx.core)

    Args:
        prefer_mlx: si True et MLX disponible, affiche un avertissement
                    car MLX ne s'intègre pas directement via torch.device
    """
    if prefer_mlx and is_mlx_available():
        print("[mlx] MLX disponible sur Apple Silicon — utilisez le backend MLX séparé.")

    if is_mps_available():
        print("[device] MPS (Apple Silicon) détecté → torch.device('mps')")
        return torch.device("mps")

    print("[device] CPU uniquement détecté → torch.device('cpu')")
    return torch.device("cpu")


def print_memory_usage():
    """Affiche l'utilisation mémoire GPU/MPS si disponible."""
    if is_mps_available():
        try:
            allocated = torch.mps.current_allocated_memory() / 1e9
            print(f"[mps] Mémoire allouée : {allocated:.2f} GB")
        except Exception:
            pass
    else:
        print("[device] Pas de GPU/MPS — pas de stats mémoire disponibles.")


def set_seed(seed: int = 42):
    """Fixe les seeds pour la reproductibilité."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if is_mps_available():
        torch.mps.manual_seed(seed)
    print(f"[seed] Seed fixée à {seed}")
