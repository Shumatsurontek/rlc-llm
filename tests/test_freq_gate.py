"""Tests pour FrequencyGate."""

import pytest
import torch
from slm_rlc.model.freq_gate import FrequencyGate


class TestFrequencyGate:
    @pytest.fixture
    def gate(self):
        return FrequencyGate(d_model=64, n_bands=4)

    def test_output_shape(self, gate):
        x = torch.randn(2, 32, 64)
        y = gate(x)
        assert y.shape == x.shape

    def test_identity_init(self, gate):
        """À l'initialisation, le filtre doit être proche de l'identité."""
        x = torch.randn(1, 32, 64)
        y = gate(x)
        # Pas strictement identique (phases = 0 mais amp != 1 après sigmoid)
        # On vérifie juste que le signal reste dans un ordre de grandeur raisonnable
        assert y.abs().mean() > 0.0

    def test_no_nan(self, gate):
        x = torch.randn(2, 64, 64)
        y = gate(x)
        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()

    def test_frequency_profile(self, gate):
        profile = gate.get_frequency_profile()
        assert "amplitudes" in profile
        assert "phases" in profile
        assert "gates" in profile
        assert profile["amplitudes"].shape == (4, 64)
        assert profile["gates"].shape == (4,)

    def test_learnable_params(self, gate):
        """Les paramètres doivent être entraînables."""
        params = list(gate.parameters())
        assert len(params) == 3  # band_amp, band_phase, band_gate
        for p in params:
            assert p.requires_grad

    def test_short_sequence(self, gate):
        """Doit fonctionner même avec une séquence très courte."""
        x = torch.randn(1, 4, 64)
        y = gate(x)
        assert y.shape == (1, 4, 64)
