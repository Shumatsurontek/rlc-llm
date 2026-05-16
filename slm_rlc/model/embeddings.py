import torch
import torch.nn as nn
import math


class SpectralPositionalEncoding(nn.Module):
    """
    Positional encoding spectral appris.
    Chaque dimension de l'embedding est associée à une fréquence
    et une phase apprises, initialisées log-uniformément.
    """

    def __init__(self, d_model: int, max_seq_len: int = 4096, n_bands: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_bands = n_bands

        # Initialisation log-uniforme des fréquences (couvre large bande)
        freqs = torch.exp(
            torch.linspace(math.log(1.0), math.log(max_seq_len / 2), d_model // 2)
        )
        self.freqs = nn.Parameter(freqs)
        self.phases = nn.Parameter(torch.zeros(d_model // 2))

        # Poids par bande fréquentielle (permet au modèle de désactiver des bandes)
        self.band_gates = nn.Parameter(torch.ones(n_bands))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L) token ids
        Returns:
            pe: (1, L, d_model) encodage de position
        """
        B, L = x.shape
        positions = torch.arange(L, device=x.device).float()  # (L,)

        # Produit position × fréquence → (L, d_model//2)
        angles = positions.unsqueeze(1) * self.freqs.unsqueeze(0) + self.phases

        # Encodage sin/cos
        pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (L, d_model)

        # Application des gates par bande
        band_size = self.d_model // self.n_bands
        gates = torch.sigmoid(self.band_gates)
        parts = []
        for i in range(self.n_bands):
            s, e = i * band_size, (i + 1) * band_size
            parts.append(pe[:, s:e] * gates[i])
        pe = torch.cat(parts, dim=-1)

        return pe.unsqueeze(0)  # (1, L, d_model)
