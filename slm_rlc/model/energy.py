import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyRegulator(nn.Module):
    """
    Régulateur d'énergie — composante R(x) du circuit RLC.

    Applique une dissipation adaptative :
        R(x) = sigmoid(W_R · x + b_R)  ∈ (0, 1)
        output = x * R(x)

    Régularisation :
        L_D = mu * ||R(x) - r_target||²
        → pousse le taux d'oubli moyen vers une valeur cible

    Hypothèse : contrôler R réduit les résonances parasites (hallucinations).
    """

    def __init__(self, d_model: int, r_target: float = 0.7):
        super().__init__()
        # Gate de dissipation (input-dependent)
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model // 4, bias=True),
            nn.SiLU(),
            nn.Linear(d_model // 4, d_model, bias=True),
        )
        # Cible de dissipation (hyperparamètre fixe, non appris via CE loss)
        self.register_buffer("r_target", torch.tensor(r_target))
        # Buffer pour loss accumulée (réinitialisé à chaque forward)
        self.dissipation_loss = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            y: (B, L, d_model) — x après dissipation sélective
        """
        R = torch.sigmoid(self.gate(x))             # (B, L, d) ∈ (0, 1)

        # Accumule la loss de dissipation (récupérée par le trainer)
        self.dissipation_loss = F.mse_loss(R.mean(), torch.sigmoid(self.r_target))

        return x * R

    def get_dissipation_rate(self, x: torch.Tensor) -> float:
        """Retourne le taux de dissipation moyen (pour monitoring)."""
        with torch.no_grad():
            return torch.sigmoid(self.gate(x)).mean().item()
