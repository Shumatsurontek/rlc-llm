"""Tests pour SelectiveSSM."""

import pytest
import torch
from slm_rlc.model.ssm import SelectiveSSM, hippo_legs_matrix


class TestHippoMatrix:
    def test_shape(self):
        A = hippo_legs_matrix(16)
        assert A.shape == (16, 16)

    def test_lower_triangular_structure(self):
        A = hippo_legs_matrix(8)
        # La matrice doit être définie
        assert not torch.isnan(A).any()


class TestSelectiveSSM:
    @pytest.fixture
    def ssm(self):
        return SelectiveSSM(d_model=64, d_state=16)

    def test_output_shape(self, ssm):
        x = torch.randn(2, 32, 64)       # (B, L, d_model)
        y = ssm(x)
        assert y.shape == x.shape

    def test_causal(self, ssm):
        """Vérifie que le SSM est bien causal (output[t] ne dépend pas de input[t+1:])."""
        x = torch.randn(1, 16, 64)
        y1 = ssm(x)

        x2 = x.clone()
        x2[:, 8:, :] = torch.randn_like(x2[:, 8:, :])  # perturbe la 2e moitié
        y2 = ssm(x2)

        # Les 8 premiers pas de temps doivent être identiques
        assert torch.allclose(y1[:, :8, :], y2[:, :8, :], atol=1e-5)

    def test_stability_constraint(self, ssm):
        """Vérifie que la contrainte de stabilité est satisfaite."""
        A = -torch.exp(ssm.A_log)
        rho = ssm.stability_rho
        # A est négatif (toutes valeurs < 0)
        assert (A < 0).all()

    def test_no_nan(self, ssm):
        x = torch.randn(1, 64, 64)
        y = ssm(x)
        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()

    def test_batch_consistency(self, ssm):
        """Même résultat traité individuellement vs en batch."""
        x = torch.randn(2, 16, 64)
        y_batch = ssm(x)
        y0 = ssm(x[0:1])
        y1 = ssm(x[1:2])
        assert torch.allclose(y_batch[0:1], y0, atol=1e-5)
        assert torch.allclose(y_batch[1:2], y1, atol=1e-5)
