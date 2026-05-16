import torch
import torch.nn as nn
import torch.nn.functional as F

from .norms import RMSNorm
from .ssm import SelectiveSSM
from .freq_gate import FrequencyGate
from .attention import LocalAttention
from .energy import EnergyRegulator
from .moe import MoEFFN


class HybridResonanceBlock(nn.Module):
    """
    Hybrid Resonance Block (HRB) — unité computationnelle centrale du SLM-RLC.

    Architecture :
        x → RMSNorm → SSM (L) → FreqGate → [résiduel]
          → RMSNorm → LocalAttn (C) → [résiduel]
          → EnergyRegulator (R) → [combinaison RLC pondérée]
          → RMSNorm → MoE FFN → [résiduel]
          → output

    Analogie :
        - SSM : inductance L (mémoire inertielle, basses fréquences)
        - LocalAttn : capacité C (réactivité locale, hautes fréquences)
        - EnergyReg : résistance R (dissipation, stabilité)
        - alpha : pondération des trois composantes (apprises)
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        n_heads: int = 8,
        attn_window: int = 64,
        n_experts: int = 4,
        k_experts: int = 1,
        n_freq_bands: int = 4,
        dropout: float = 0.0,
        stability_rho: float = 0.99,
        r_target: float = 0.7,
    ):
        super().__init__()

        # Normalisation
        self.norm_ssm  = RMSNorm(d_model)
        self.norm_attn = RMSNorm(d_model)
        self.norm_ffn  = RMSNorm(d_model)

        # Composante L — Inductance (mémoire longue)
        self.ssm   = SelectiveSSM(d_model, d_state, stability_rho=stability_rho)
        self.fgate = FrequencyGate(d_model, n_freq_bands)

        # Composante C — Capacité (réactivité locale)
        self.attn  = LocalAttention(d_model, n_heads, attn_window, dropout)

        # Composante R — Résistance (dissipation)
        self.energy = EnergyRegulator(d_model, r_target=r_target)

        # Pondération RLC apprise (alpha_L, alpha_C, alpha_skip)
        self.alpha = nn.Parameter(torch.tensor([1.0, 1.0, 0.5]))

        # MoE FFN
        self.ffn = MoEFFN(d_model, n_experts, k_experts)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            out: (B, L, d_model)
        """
        # === Composante L : SSM + filtrage fréquentiel ===
        ssm_out = self.ssm(self.norm_ssm(x))       # mémoire inertielle
        ssm_out = self.fgate(ssm_out)               # filtrage spectral

        # === Composante C : Attention locale ===
        attn_out = self.attn(self.norm_attn(x))     # réactivité capacitive

        # === Combinaison RLC pondérée ===
        a = F.softmax(self.alpha, dim=0)
        combined = a[0] * ssm_out + a[1] * attn_out + a[2] * x

        # === Composante R : Dissipation énergétique ===
        combined = self.energy(combined)

        # Skip connection principal
        x = x + self.dropout(combined)

        # === MoE FFN ===
        x = x + self.dropout(self.ffn(self.norm_ffn(x)))

        return x

    def get_auxiliary_losses(self) -> dict:
        """Retourne les losses auxiliaires pour le trainer."""
        return {
            "dissipation": self.energy.dissipation_loss,
            "moe_balance": self.ffn.aux_loss,
        }
