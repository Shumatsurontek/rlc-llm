"""Model package — composants de l'architecture RLC/SSM."""

from .norms import RMSNorm
from .embeddings import SpectralPositionalEncoding
from .ssm import SelectiveSSM
from .freq_gate import FrequencyGate
from .attention import LocalAttention
from .energy import EnergyRegulator
from .moe import MoEFFN
from .hrb import HybridResonanceBlock
from .slm import SLM_RLC

__all__ = [
    "RMSNorm",
    "SpectralPositionalEncoding",
    "SelectiveSSM",
    "FrequencyGate",
    "LocalAttention",
    "EnergyRegulator",
    "MoEFFN",
    "HybridResonanceBlock",
    "SLM_RLC",
]
