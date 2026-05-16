"""SLM-RLC — Small Language Model hybride RLC/SSM."""

from .config import SLMConfig, ModelConfig, TrainingConfig, DataConfig
from .model.slm import SLM_RLC

__all__ = ["SLM_RLC", "SLMConfig", "ModelConfig", "TrainingConfig", "DataConfig"]
__version__ = "0.1.0"
