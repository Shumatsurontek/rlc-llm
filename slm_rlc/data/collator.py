"""Collator : padding + création du batch."""

from typing import List, Dict
import torch


class DataCollator:
    """
    Collator pour séquences de longueur variable.
    Pad à droite jusqu'au max de la batch, crée l'attention_mask.
    """

    def __init__(self, pad_id: int = 0, max_seq_len: int = 1024):
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len

    def __call__(self, samples: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Args:
            samples: liste de dicts avec clé 'input_ids' (List[int])
        Returns:
            batch dict avec 'input_ids' (B, L) et 'attention_mask' (B, L)
        """
        ids_list = [s["input_ids"][:self.max_seq_len] for s in samples]
        max_len = max(len(ids) for ids in ids_list)

        padded_ids  = []
        attn_masks  = []
        for ids in ids_list:
            pad_len = max_len - len(ids)
            padded_ids.append(ids + [self.pad_id] * pad_len)
            attn_masks.append([1] * len(ids) + [0] * pad_len)

        return {
            "input_ids":      torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        }
