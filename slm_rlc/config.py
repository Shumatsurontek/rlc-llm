from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    # Architecture
    vocab_size: int = 32000
    d_model: int = 256              # V1: 256 | V2: 512 | V3: 1024
    n_layers: int = 8               # V1: 8   | V2: 16  | V3: 32
    d_state: int = 16               # Dimension état SSM
    n_heads: int = 8                # Têtes d'attention
    attn_window: int = 64           # Fenêtre attention locale (tokens)
    n_experts: int = 4              # Experts MoE
    k_experts: int = 1              # Top-k actifs par token
    n_freq_bands: int = 4           # Bandes fréquentielles FrequencyGate
    max_seq_len: int = 1024         # Longueur max séquence
    dropout: float = 0.0

    # Stabilité SSM
    stability_rho: float = 0.99     # Rayon spectral max pour A

    # Régularisation énergétique
    r_target: float = 0.7           # Cible dissipation EnergyRegulator


@dataclass
class TrainingConfig:
    # Optimiseur
    lr: float = 3e-4
    lr_min: float = 1e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Schedule
    warmup_steps: int = 2000
    max_steps: int = 100_000
    lr_decay_steps: int = 100_000

    # Batch
    batch_size: int = 32
    grad_accumulation: int = 4
    seq_length: int = 512

    # Loss weights
    lambda_energy: float = 1e-3
    mu_dissipation: float = 1e-3
    nu_moe: float = 1e-2

    # Logging / checkpoints
    log_every: int = 100
    eval_every: int = 1000
    save_every: int = 5000
    checkpoint_dir: str = "checkpoints/"
    wandb_project: str = "slm-rlc"
    wandb_offline: bool = True      # Mode offline par défaut


@dataclass
class DataConfig:
    dataset_path: str = "data/wikitext-103"
    tokenizer_path: str = "tokenizer/spm.model"
    num_workers: int = 4
    prefetch_factor: int = 2


@dataclass
class SLMConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self):
        pass

    # Factory: SLMConfig(vocab_size=..., d_model=...) → delegates to ModelConfig
    @classmethod
    def from_model_kwargs(cls, **kwargs) -> "SLMConfig":
        """Crée une SLMConfig avec les kwargs de ModelConfig."""
        return cls(model=ModelConfig(**kwargs))
