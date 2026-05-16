import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertFFN(nn.Module):
    """Expert individuel : FFN avec activation SwiGLU."""
    def __init__(self, d_model: int, d_ff: int = None):
        super().__init__()
        d_ff = d_ff or d_model * 4
        # SwiGLU : gate × SiLU(linear)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj   = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEFFN(nn.Module):
    """
    Mixture-of-Experts FFN léger avec routage top-k.
    Sparse activation : seuls k experts sur n_experts sont activés par token.
    Paramètres actifs ≈ d²/n_experts * k  << d² (FFN dense)
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        k_experts: int = 1,
        d_ff: int = None,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.k_experts = k_experts

        self.experts = nn.ModuleList([
            ExpertFFN(d_model, d_ff) for _ in range(n_experts)
        ])
        # Router : project vers scores d'expert
        self.router = nn.Linear(d_model, n_experts, bias=False)

        # Auxiliary loss (load balancing) — mis à jour au forward
        self.aux_loss = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            y: (B, L, d_model)
        """
        B, L, d = x.shape
        x_flat = x.view(B * L, d)                           # (N, d)

        # Routage
        router_logits = self.router(x_flat)                  # (N, n_experts)
        router_probs  = F.softmax(router_logits, dim=-1)

        # Top-k sélection
        topk_probs, topk_idx = torch.topk(router_probs, self.k_experts, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # renorm

        # Auxiliary load balancing loss (Switch Transformer)
        fraction_per_expert = torch.zeros(self.n_experts, device=x.device)
        for k in range(self.k_experts):
            for e in range(self.n_experts):
                fraction_per_expert[e] += (topk_idx[:, k] == e).float().mean()
        fraction_per_expert = fraction_per_expert / self.k_experts
        self.aux_loss = self.n_experts * (router_probs.mean(0) * fraction_per_expert).sum()

        # Application des experts
        out = torch.zeros_like(x_flat)
        for k in range(self.k_experts):
            expert_idx = topk_idx[:, k]                     # (N,)
            for e in range(self.n_experts):
                mask = (expert_idx == e)
                if mask.any():
                    out[mask] += topk_probs[mask, k].unsqueeze(-1) * \
                                 self.experts[e](x_flat[mask])

        return out.view(B, L, d)
