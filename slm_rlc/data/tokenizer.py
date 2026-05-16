"""Wrapper SentencePiece pour la tokenisation."""

from pathlib import Path
from typing import List, Union


class SentencePieceTokenizer:
    """
    Wrapper léger autour de sentencepiece.SentencePieceProcessor.
    Expose encode / decode / batch_encode.
    """

    def __init__(self, model_path: str):
        try:
            import sentencepiece as spm
        except ImportError:
            raise ImportError("Installez sentencepiece : pip install sentencepiece")

        self.sp = spm.SentencePieceProcessor()
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Modèle SentencePiece introuvable : {path}")
        self.sp.Load(str(path))

    @property
    def vocab_size(self) -> int:
        return self.sp.GetPieceSize()

    @property
    def bos_id(self) -> int:
        return self.sp.bos_id()

    @property
    def eos_id(self) -> int:
        return self.sp.eos_id()

    @property
    def pad_id(self) -> int:
        return self.sp.pad_id()

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids = self.sp.Encode(text)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        return self.sp.Decode(ids)

    def batch_encode(
        self, texts: List[str], add_bos: bool = True, add_eos: bool = False
    ) -> List[List[int]]:
        return [self.encode(t, add_bos, add_eos) for t in texts]
