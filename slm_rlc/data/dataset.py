"""
Dataset streaming basé sur WebDataset.
Supporte les archives .tar locales ou distantes (HuggingFace datasets / S3).
"""

from pathlib import Path
from typing import Iterator, Optional
import torch
from torch.utils.data import DataLoader, IterableDataset


class TextChunkDataset(IterableDataset):
    """
    Dataset itérable qui lit des fichiers texte et les découpe en chunks
    de taille fixe (seq_length tokens).

    Si webdataset n'est pas disponible, retombe sur un dataset simple
    basé sur des fichiers .txt locaux.
    """

    def __init__(
        self,
        dataset_path: str,
        tokenizer,
        seq_length: int = 512,
        split: str = "train",
    ):
        self.dataset_path = Path(dataset_path)
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.split = split

    def _iter_files(self) -> Iterator[str]:
        """Itère sur les fichiers texte du répertoire."""
        path = self.dataset_path
        if path.is_file():
            yield str(path)
        elif path.is_dir():
            for f in sorted(path.glob("**/*.txt")):
                yield str(f)
        else:
            raise FileNotFoundError(f"Dataset introuvable : {path}")

    def __iter__(self) -> Iterator[dict]:
        token_buffer = []
        for file_path in self._iter_files():
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            ids = self.tokenizer.encode(text, add_bos=True, add_eos=False)
            token_buffer.extend(ids)

            # Émet des chunks de taille seq_length + 1 (pour le shift LM)
            while len(token_buffer) >= self.seq_length + 1:
                chunk = token_buffer[: self.seq_length + 1]
                token_buffer = token_buffer[self.seq_length:]
                yield {"input_ids": chunk}


class WebDatasetWrapper(IterableDataset):
    """
    Wrapper WebDataset pour les archives .tar streamées.
    Nécessite : pip install webdataset
    """

    def __init__(self, urls: str, tokenizer, seq_length: int = 512):
        try:
            import webdataset as wds
        except ImportError:
            raise ImportError("Installez webdataset : pip install webdataset")

        self.dataset = (
            wds.WebDataset(urls, resampled=True)
            .decode("utf-8")
            .to_tuple("txt")
            .map(lambda x: {"text": x[0]})
        )
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self._buffer = []

    def __iter__(self) -> Iterator[dict]:
        for sample in self.dataset:
            ids = self.tokenizer.encode(sample["text"], add_bos=True)
            self._buffer.extend(ids)
            while len(self._buffer) >= self.seq_length + 1:
                chunk = self._buffer[: self.seq_length + 1]
                self._buffer = self._buffer[self.seq_length:]
                yield {"input_ids": chunk}


def build_dataloader(cfg, split: str = "train", tokenizer=None) -> DataLoader:
    """
    Construit un DataLoader à partir de la config.

    Args:
        cfg: DataConfig
        split: 'train' ou 'eval'
        tokenizer: instance SentencePieceTokenizer (facultatif si déjà chargé)

    Returns:
        DataLoader itérable
    """
    from .tokenizer import SentencePieceTokenizer
    from .collator import DataCollator

    if tokenizer is None:
        tokenizer = SentencePieceTokenizer(cfg.tokenizer_path)

    dataset_path = cfg.dataset_path
    seq_length = getattr(cfg, "seq_length", 512)

    dataset = TextChunkDataset(
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        seq_length=seq_length,
        split=split,
    )

    collator = DataCollator(pad_id=tokenizer.pad_id, max_seq_len=seq_length + 1)

    return DataLoader(
        dataset,
        batch_size=1,               # le batch_size réel est géré par le Trainer
        collate_fn=collator,
        num_workers=0,              # IterableDataset non compatible avec num_workers > 0 sans worker_init_fn
        pin_memory=False,
    )
