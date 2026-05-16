import torch
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class LossConfig:
    lambda_energy: float = 1e-3      # Poids régularisation énergétique ||h_t||²
    mu_dissipation: float = 1e-3     # Poids loss dissipation (R → r_target)
    nu_moe: float = 1e-2             # Poids load balancing MoE
    gamma_freq: float = 1e-4         # Poids orthogonalité fréquentielle


def compute_loss(
    model,
    input_ids: torch.Tensor,    # (B, L)
    cfg: LossConfig = None,
) -> tuple[torch.Tensor, dict]:
    """
    Loss composite :
        L = L_CE + lambda·L_energy + mu·L_dissipation + nu·L_moe + gamma·L_freq

    Returns:
        total_loss: scalar tensor
        loss_dict: détail des composantes (pour logging)
    """
    if cfg is None:
        cfg = LossConfig()

    # Forward (entrée = tokens sauf dernier, cible = tokens sauf premier)
    logits = model(input_ids[:, :-1])              # (B, L-1, V)
    targets = input_ids[:, 1:]                     # (B, L-1)

    # L_CE : cross-entropy standard
    L_ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
    )

    # Losses auxiliaires des blocs HRB
    L_diss = torch.tensor(0.0, device=input_ids.device)
    L_moe  = torch.tensor(0.0, device=input_ids.device)

    for block in model.blocks:
        aux = block.get_auxiliary_losses()
        L_diss = L_diss + aux["dissipation"]
        L_moe  = L_moe  + aux["moe_balance"]

    L_diss = L_diss / len(model.blocks)
    L_moe  = L_moe  / len(model.blocks)

    # L_energy : régularise les paramètres de la normalisation finale (proxy)
    L_energy = sum(
        p.norm() for p in model.final_norm.parameters()
    ) * cfg.lambda_energy

    # Loss totale
    total = (
        L_ce
        + cfg.mu_dissipation * L_diss
        + cfg.nu_moe * L_moe
        + L_energy
    )

    loss_dict = {
        "loss_ce": L_ce.item(),
        "loss_dissipation": L_diss.item(),
        "loss_moe_balance": L_moe.item(),
        "loss_energy": L_energy.item() if isinstance(L_energy, torch.Tensor) else L_energy,
        "loss_total": total.item(),
        "perplexity": torch.exp(L_ce).item(),
    }

    return total, loss_dict
