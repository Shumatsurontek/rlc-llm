"""Calcul de perplexité sur des datasets de référence."""

import torch
import torch.nn.functional as F
from typing import Optional
from pathlib import Path


@torch.no_grad()
def compute_perplexity(
    model: torch.nn.Module,
    dataset_path: str,
    tokenizer,
    seq_length: int = 512,
    stride: int = 256,
    device: Optional[torch.device] = None,
    max_batches: Optional[int] = None,
) -> float:
    """
    Calcule la perplexité sur un fichier texte avec fenêtre glissante.

    Args:
        model: SLM_RLC (en mode eval)
        dataset_path: chemin vers un fichier texte
        tokenizer: SentencePieceTokenizer
        seq_length: longueur de la fenêtre de contexte
        stride: décalage entre les fenêtres (< seq_length pour overlap)
        device: device cible
        max_batches: limite le nombre de fenêtres évaluées

    Returns:
        perplexité (float)
    """
    device = device or next(model.parameters()).device
    model.eval()

    text = Path(dataset_path).read_text(encoding="utf-8", errors="ignore")
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    ids_t = torch.tensor(ids, dtype=torch.long, device=device)

    total_nll = 0.0
    total_tokens = 0
    n_batches = 0

    for start in range(0, len(ids_t) - seq_length, stride):
        if max_batches is not None and n_batches >= max_batches:
            break

        chunk = ids_t[start : start + seq_length + 1].unsqueeze(0)  # (1, L+1)
        if chunk.shape[1] < 2:
            break

        logits = model(chunk[:, :-1])                               # (1, L, V)
        targets = chunk[:, 1:]                                      # (1, L)

        # NLL seulement sur la portion non-overlapping (après le stride)
        target_len = min(stride, targets.shape[1])
        nll = F.cross_entropy(
            logits[:, -target_len:, :].reshape(-1, logits.size(-1)),
            targets[:, -target_len:].reshape(-1),
            reduction="sum",
        )
        total_nll += nll.item()
        total_tokens += target_len
        n_batches += 1

    ppl = torch.exp(torch.tensor(total_nll / max(total_tokens, 1))).item()
    return ppl
