import torch
import torch.nn as nn
from typing import Optional

from ..config import ModelConfig, SLMConfig
from .norms import RMSNorm
from .embeddings import SpectralPositionalEncoding
from .hrb import HybridResonanceBlock


class SLM_RLC(nn.Module):
    """
    Small Language Model — Architecture Résonante Locale (RLC/SSM).

    Composition :
        token_embedding  : vocabulaire → d_model
        pos_encoding     : Spectral Positional Encoding appris
        blocks           : N × HybridResonanceBlock (L+C+R+MoE)
        final_norm       : RMSNorm
        lm_head          : d_model → vocab_size (logits)

    Le modèle est causal (génération autoregressive).
    """

    def __init__(self, cfg):
        super().__init__()
        # Accepte ModelConfig, SLMConfig ou un dict de kwargs
        if isinstance(cfg, SLMConfig):
            cfg = cfg.model
        elif isinstance(cfg, dict):
            cfg = ModelConfig(**cfg)
        self.cfg = cfg

        # Embedding de tokens
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # Positional encoding spectral appris
        self.pos_encoding = SpectralPositionalEncoding(
            cfg.d_model, cfg.max_seq_len, cfg.n_freq_bands
        )

        # Empilement de blocs HRB
        self.blocks = nn.ModuleList([
            HybridResonanceBlock(
                d_model=cfg.d_model,
                d_state=cfg.d_state,
                n_heads=cfg.n_heads,
                attn_window=cfg.attn_window,
                n_experts=cfg.n_experts,
                k_experts=cfg.k_experts,
                n_freq_bands=cfg.n_freq_bands,
                dropout=cfg.dropout,
                stability_rho=cfg.stability_rho,
                r_target=cfg.r_target,
            )
            for _ in range(cfg.n_layers)
        ])

        # Normalisation finale
        self.final_norm = RMSNorm(cfg.d_model)

        # Tête de langage (partagée avec l'embedding pour réduire les params)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying : lm_head et token_embedding partagent les poids
        self.lm_head.weight = self.token_embedding.weight

        # Initialisation des poids
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,          # (B, L)
        attention_mask: Optional[torch.Tensor] = None,  # (B, L) — réservé
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (B, L) indices de tokens
            attention_mask: non utilisé pour l'instant (prévu pour padding)
        Returns:
            logits: (B, L, vocab_size)
        """
        B, L = input_ids.shape
        assert L <= self.cfg.max_seq_len, \
            f"Séquence trop longue : {L} > {self.cfg.max_seq_len}"

        # Embedding + position
        x = self.token_embedding(input_ids)         # (B, L, d_model)
        x = x + self.pos_encoding(input_ids)        # + SPE (1, L, d_model)

        # Blocs HRB
        for block in self.blocks:
            x = block(x)

        # Normalisation finale + projection vocabulaire
        x = self.final_norm(x)                      # (B, L, d_model)
        logits = self.lm_head(x)                    # (B, L, vocab_size)

        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,          # (1, L)
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """
        Génération autoregressive avec top-k / top-p sampling.

        Args:
            input_ids: (1, L) prompt tokenisé
            max_new_tokens: nombre de tokens à générer
            temperature: température d'échantillonnage (1.0 = neutre)
            top_k: garder les k meilleurs tokens (0 = désactivé)
            top_p: nucleus sampling (1.0 = désactivé)
        Returns:
            ids: (1, L + max_new_tokens) — prompt + génération
        """
        self.eval()
        ids = input_ids.clone()

        for _ in range(max_new_tokens):
            # Tronque si trop long
            ids_ctx = ids[:, -self.cfg.max_seq_len:]

            logits = self.forward(ids_ctx)          # (1, L_ctx, V)
            next_logits = logits[:, -1, :]          # (1, V) — dernier token

            # Température
            next_logits = next_logits / max(temperature, 1e-6)

            # Top-k
            if top_k > 0:
                topk_vals, _ = torch.topk(next_logits, top_k)
                threshold = topk_vals[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < threshold, float('-inf'))

            # Top-p (nucleus)
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs - torch.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove] = float('-inf')
                next_logits = torch.zeros_like(next_logits).scatter(1, sorted_idx, sorted_logits)

            probs = torch.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)   # (1, 1)
            ids = torch.cat([ids, next_id], dim=1)

        return ids

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Retourne le nombre de paramètres du modèle."""
        params = self.parameters() if not trainable_only else \
                 filter(lambda p: p.requires_grad, self.parameters())
        return sum(p.numel() for p in params)
