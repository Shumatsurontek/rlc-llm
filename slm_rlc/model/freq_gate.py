import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyGate(nn.Module):
    """
    Filtre spectral appris dans le domaine fréquentiel.
    Applique des masques complexes (amplitude + phase) par bande fréquentielle.

    Pipeline : x → FFT → masques appris par bande → IFFT → y
    """

    def __init__(self, d_model: int, n_bands: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_bands = n_bands

        # Amplitude par bande (initialisée à 1 = identité)
        self.band_amp = nn.Parameter(torch.ones(n_bands, d_model))
        # Phase par bande (initialisée à 0 = sans déphasage)
        self.band_phase = nn.Parameter(torch.zeros(n_bands, d_model))
        # Gate soft pour activer/désactiver des bandes
        self.band_gate = nn.Parameter(torch.ones(n_bands))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model) — domaine temporel
        Returns:
            y: (B, L, d_model) — domaine temporel filtré
        """
        B, L, d = x.shape
        orig_device = x.device

        # MPS ne supporte pas bien torch.fft — on compute sur CPU si nécessaire
        x_fft = x.cpu() if orig_device.type == "mps" else x

        # FFT sur la dimension temporelle
        X_freq = torch.fft.rfft(x_fft, dim=1)      # (B, L//2+1, d)
        freq_len = X_freq.shape[1]

        # Application des masques par bande
        band_size = max(1, freq_len // self.n_bands)
        gates = torch.sigmoid(self.band_gate).cpu() if orig_device.type == "mps" else torch.sigmoid(self.band_gate)
        band_amp = self.band_amp.cpu() if orig_device.type == "mps" else self.band_amp
        band_phase = self.band_phase.cpu() if orig_device.type == "mps" else self.band_phase

        parts = []
        for i in range(self.n_bands):
            s = i * band_size
            e = min((i + 1) * band_size, freq_len)
            if s >= e:
                continue

            amp   = torch.sigmoid(band_amp[i])    # (d,) ∈ (0, 1)
            phase = band_phase[i]                  # (d,)

            # Masque complexe : amplitude × exp(j·phase)
            mask = amp * torch.exp(1j * phase) * gates[i]  # (d,) complex
            parts.append(X_freq[:, s:e, :] * mask.unsqueeze(0).unsqueeze(0))

        X_filtered = torch.cat(parts, dim=1) if parts else X_freq
        if X_filtered.shape[1] < freq_len:
            X_filtered = torch.cat([X_filtered, X_freq[:, X_filtered.shape[1]:, :]], dim=1)

        # IFFT pour revenir dans le domaine temporel
        y = torch.fft.irfft(X_filtered, n=L, dim=1)  # (B, L, d)
        return y.to(orig_device)

    def get_frequency_profile(self) -> dict:
        """Retourne le profil fréquentiel appris (pour analyse/visualisation)."""
        return {
            "amplitudes": torch.sigmoid(self.band_amp).detach().cpu(),
            "phases": self.band_phase.detach().cpu(),
            "gates": torch.sigmoid(self.band_gate).detach().cpu(),
        }
