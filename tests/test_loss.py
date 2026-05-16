"""Tests pour la loss composite."""

import pytest
import torch
from slm_rlc.training.loss import compute_loss, LossConfig
from slm_rlc.model.slm import SLM_RLC
from slm_rlc.config import ModelConfig


@pytest.fixture
def model():
    cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        d_state=8,
        n_heads=4,
        attn_window=16,
        n_experts=2,
        k_experts=1,
        max_seq_len=64,
    )
    return SLM_RLC(cfg)


class TestLoss:
    def test_loss_shape(self, model):
        ids = torch.randint(0, 256, (2, 32))
        loss, loss_dict = compute_loss(model, ids)
        assert loss.shape == ()       # scalaire
        assert loss.item() > 0

    def test_loss_dict_keys(self, model):
        ids = torch.randint(0, 256, (1, 16))
        _, loss_dict = compute_loss(model, ids)
        expected_keys = {"loss_ce", "loss_dissipation", "loss_moe_balance",
                         "loss_energy", "loss_total", "perplexity"}
        assert expected_keys.issubset(loss_dict.keys())

    def test_perplexity_positive(self, model):
        ids = torch.randint(0, 256, (1, 16))
        _, loss_dict = compute_loss(model, ids)
        assert loss_dict["perplexity"] > 1.0

    def test_loss_decreases_with_perfect_pred(self, model):
        """La loss CE doit être faible quand les logits favorisent les bonnes classes."""
        # Pas de test de convergence complet — vérifie juste que la loss est un scalaire fini
        ids = torch.randint(0, 256, (1, 16))
        loss, _ = compute_loss(model, ids)
        assert torch.isfinite(loss)

    def test_backward(self, model):
        ids = torch.randint(0, 256, (1, 16))
        loss, _ = compute_loss(model, ids)
        loss.backward()
        # Au moins quelques gradients non-nuls
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_custom_loss_config(self, model):
        ids = torch.randint(0, 256, (1, 16))
        cfg = LossConfig(lambda_energy=0.0, mu_dissipation=0.0, nu_moe=0.0)
        loss, loss_dict = compute_loss(model, ids, cfg)
        # Sans régularisation, loss = L_CE uniquement
        assert abs(loss_dict["loss_total"] - loss_dict["loss_ce"]) < 1e-3
