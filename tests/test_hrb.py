"""Tests pour HybridResonanceBlock et le modèle SLM_RLC complet."""

import pytest
import torch
from slm_rlc.model.hrb import HybridResonanceBlock
from slm_rlc.model.slm import SLM_RLC
from slm_rlc.config import ModelConfig


class TestHybridResonanceBlock:
    @pytest.fixture
    def hrb(self):
        return HybridResonanceBlock(
            d_model=64,
            d_state=8,
            n_heads=4,
            attn_window=16,
            n_experts=2,
            k_experts=1,
            n_freq_bands=4,
            dropout=0.0,
        )

    def test_output_shape(self, hrb):
        x = torch.randn(2, 32, 64)
        y = hrb(x)
        assert y.shape == x.shape

    def test_no_nan(self, hrb):
        x = torch.randn(2, 32, 64)
        y = hrb(x)
        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()

    def test_auxiliary_losses(self, hrb):
        x = torch.randn(1, 16, 64)
        _ = hrb(x)
        aux = hrb.get_auxiliary_losses()
        assert "dissipation" in aux
        assert "moe_balance" in aux
        assert isinstance(aux["dissipation"], torch.Tensor)
        assert isinstance(aux["moe_balance"], torch.Tensor)

    def test_gradient_flow(self, hrb):
        x = torch.randn(1, 16, 64, requires_grad=True)
        y = hrb(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestSLM_RLC:
    @pytest.fixture
    def model(self):
        cfg = ModelConfig(
            vocab_size=256,
            d_model=64,
            n_layers=2,
            d_state=8,
            n_heads=4,
            attn_window=16,
            n_experts=2,
            k_experts=1,
            n_freq_bands=4,
            max_seq_len=64,
        )
        return SLM_RLC(cfg)

    def test_output_shape(self, model):
        ids = torch.randint(0, 256, (2, 32))
        logits = model(ids)
        assert logits.shape == (2, 32, 256)

    def test_num_parameters(self, model):
        n = model.num_parameters()
        assert n > 0
        print(f"\nParamètres : {n / 1e3:.1f}K")

    def test_no_nan_forward(self, model):
        ids = torch.randint(0, 256, (1, 32))
        logits = model(ids)
        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_weight_tying(self, model):
        """lm_head et token_embedding partagent les mêmes poids."""
        assert model.lm_head.weight is model.token_embedding.weight

    def test_seq_too_long_raises(self, model):
        ids = torch.randint(0, 256, (1, 100))  # > max_seq_len=64
        with pytest.raises(AssertionError):
            model(ids)

    @torch.no_grad()
    def test_generate(self, model):
        ids = torch.randint(0, 256, (1, 8))
        out = model.generate(ids, max_new_tokens=5, temperature=1.0)
        assert out.shape == (1, 13)  # 8 + 5

    def test_gradient_flow(self, model):
        ids = torch.randint(0, 256, (1, 16))
        logits = model(ids)
        loss = logits.sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is None:
                pytest.fail(f"Pas de gradient pour : {name}")
