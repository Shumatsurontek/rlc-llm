import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def hippo_legs_matrix(N: int) -> torch.Tensor:
    """Initialisation HIPPO-LegS pour la matrice A."""
    P = torch.sqrt(1 + 2 * torch.arange(N).float())
    A = P.unsqueeze(1) * P.unsqueeze(0)
    A = torch.tril(A) - torch.diag(torch.arange(N).float())
    return -A


class SelectiveSSM(nn.Module):
    """
    SSM sélectif style Mamba.
    Complexité : O(L·d) — linéaire en longueur de séquence.

    Équations :
        h(t+1) = A_bar·h(t) + B(x_t)·x_t
        y(t)   = C(x_t)·h(t) + D·x_t

    Où A_bar, B, C, Δ sont fonctions de x (sélectivité).
    Contrainte de stabilité : |λᵢ(A)| ≤ ρ < 1
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        dt_rank: int = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        stability_rho: float = 0.99,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.stability_rho = stability_rho
        dt_rank = dt_rank or math.ceil(d_model / 16)

        # Convolution causale locale (dépendances très courtes)
        self.conv1d = nn.Conv1d(
            d_model, d_model, d_conv,
            padding=d_conv - 1, groups=d_model, bias=True
        )

        # Projection input pour B, C, Δ sélectifs
        self.x_proj = nn.Linear(d_model, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_model, bias=True)

        # Initialisation dt (log-uniforme entre dt_min et dt_max)
        dt_init = torch.exp(
            torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        self.dt_proj.bias.data = torch.log(dt_init)

        # Matrice A (log-paramétrée pour garantir A < 0 → stabilité)
        # Stocke log(-diag(A)) pour le cas diagonal simplifié
        A_diag = -torch.exp(torch.randn(d_model, d_state) * 0.1)
        self.A_log = nn.Parameter(torch.log(-A_diag))

        # Skip connection (terme D)
        self.D = nn.Parameter(torch.ones(d_model))

        # Projections in/out
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self._dt_rank = dt_rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            y: (B, L, d_model)
        """
        B, L, d = x.shape

        # Projection gated
        xz = self.in_proj(x)                              # (B, L, 2d)
        x_in, z = xz.chunk(2, dim=-1)                     # (B, L, d) × 2

        # Convolution causale (dépendances courtes — composante rapide)
        x_conv = self.conv1d(x_in.transpose(1, 2))        # (B, d, L+pad)
        x_conv = x_conv[:, :, :L].transpose(1, 2)         # (B, L, d)
        x_conv = F.silu(x_conv)

        # Projections sélectives B, C, Δ
        x_dbl = self.x_proj(x_conv)                       # (B, L, dt_rank + 2*d_state)
        delta_raw = x_dbl[:, :, :self._dt_rank]
        B_x = x_dbl[:, :, self._dt_rank:self._dt_rank + self.d_state]
        C_x = x_dbl[:, :, self._dt_rank + self.d_state:]

        # Δ (pas de discrétisation — contrôle sélectivité temporelle)
        delta = F.softplus(self.dt_proj(delta_raw))        # (B, L, d)

        # A discret (ZOH) : A_bar = exp(Δ · A)
        A = -torch.exp(self.A_log)                         # (d, d_state)
        # Contrainte de stabilité spectrale
        A = A * (self.stability_rho / (torch.abs(A).max() + 1e-8)).clamp(max=1.0)

        # Scan récurrent
        y = self._sequential_scan(x_conv, delta, A, B_x, C_x)

        # Skip connection + gate
        y = y + x_conv * self.D.unsqueeze(0).unsqueeze(0)
        y = y * F.silu(z)

        return self.out_proj(y)

    def _sequential_scan(
        self,
        x: torch.Tensor,      # (B, L, d)
        delta: torch.Tensor,  # (B, L, d)
        A: torch.Tensor,      # (d, d_state)
        B: torch.Tensor,      # (B, L, d_state)
        C: torch.Tensor,      # (B, L, d_state)
    ) -> torch.Tensor:
        """Scan séquentiel O(L). À remplacer par parallel_scan pour production."""
        B_sz, L, d = x.shape
        h = torch.zeros(B_sz, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []

        for t in range(L):
            # Discrétisation ZOH
            dA = torch.exp(delta[:, t, :].unsqueeze(-1) * A.unsqueeze(0))  # (B, d, d_state)
            dB = delta[:, t, :].unsqueeze(-1) * B[:, t, :].unsqueeze(1)   # (B, d, d_state)

            h = dA * h + dB * x[:, t, :].unsqueeze(-1)                    # (B, d, d_state)
            y_t = (h * C[:, t, :].unsqueeze(1)).sum(-1)                   # (B, d)
            ys.append(y_t)

        return torch.stack(ys, dim=1)  # (B, L, d)
