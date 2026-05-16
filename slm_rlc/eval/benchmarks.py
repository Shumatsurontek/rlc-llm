"""
Évaluation sur des benchmarks standards (LAMBADA, HellaSwag, TruthfulQA).
Implémentations minimales — suffisantes pour un premier benchmark.
"""

import torch
import torch.nn.functional as F
from typing import Optional, List, Dict
from pathlib import Path
import json


@torch.no_grad()
def lambada_accuracy(
    model: torch.nn.Module,
    tokenizer,
    dataset_path: str,
    device: Optional[torch.device] = None,
    max_samples: Optional[int] = None,
) -> float:
    """
    Calcule l'accuracy LAMBADA : prédit le dernier mot d'un passage.

    Format attendu du dataset : JSONL avec champ 'text'.
    """
    device = device or next(model.parameters()).device
    model.eval()

    correct = 0
    total = 0
    path = Path(dataset_path)

    with open(path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            sample = json.loads(line)
            text: str = sample["text"]

            # Sépare le contexte du mot cible (dernier mot)
            words = text.strip().split()
            if len(words) < 2:
                continue
            context = " ".join(words[:-1])
            target_word = " " + words[-1]  # espace avant le mot

            ctx_ids = tokenizer.encode(context, add_bos=True, add_eos=False)
            tgt_ids = tokenizer.encode(target_word, add_bos=False, add_eos=False)
            full_ids = ctx_ids + tgt_ids

            ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)
            if ids_t.shape[1] < 2:
                continue

            logits = model(ids_t[:, :-1])              # (1, L-1, V)
            # Prend les logits correspondant aux tokens cibles
            tgt_start = len(ctx_ids) - 1
            pred_ids = logits[0, tgt_start:].argmax(-1).tolist()
            correct += int(pred_ids == tgt_ids)
            total += 1

    return correct / max(total, 1)


@torch.no_grad()
def hellaswag_accuracy(
    model: torch.nn.Module,
    tokenizer,
    dataset_path: str,
    device: Optional[torch.device] = None,
    max_samples: Optional[int] = None,
) -> float:
    """
    Calcule l'accuracy HellaSwag (0-shot) : choisit le meilleur complètement.

    Format attendu : JSONL avec champs 'ctx', 'endings', 'label'.
    """
    device = device or next(model.parameters()).device
    model.eval()

    correct = 0
    total = 0
    path = Path(dataset_path)

    with open(path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            sample = json.loads(line)
            ctx: str = sample.get("ctx", "")
            endings: List[str] = sample["endings"]
            label: int = int(sample["label"])

            ctx_ids = tokenizer.encode(ctx, add_bos=True, add_eos=False)

            best_score = float("inf")
            best_idx = -1

            for idx, ending in enumerate(endings):
                end_ids = tokenizer.encode(ending, add_bos=False, add_eos=False)
                full_ids = ctx_ids + end_ids
                ids_t = torch.tensor([full_ids], dtype=torch.long, device=device)

                if ids_t.shape[1] < 2:
                    continue

                logits = model(ids_t[:, :-1])          # (1, L-1, V)
                targets = ids_t[:, 1:]                 # (1, L-1)

                # NLL sur le suffixe (l'ending)
                end_start = len(ctx_ids) - 1
                nll = F.cross_entropy(
                    logits[:, end_start:, :].reshape(-1, logits.size(-1)),
                    targets[:, end_start:].reshape(-1),
                ).item()

                if nll < best_score:
                    best_score = nll
                    best_idx = idx

            correct += int(best_idx == label)
            total += 1

    return correct / max(total, 1)
