"""
Analyse fréquentielle des états latents h_t.
Vérifie que le modèle apprend des représentations fréquentiellement structurées.
"""

import torch
import numpy as np
from typing import Optional


def analyze_state_spectrum(
    model,
    input_ids: torch.Tensor,
    layer_idx: int = -1,
    plot: bool = True,
    save_path: Optional[str] = None,
) -> dict:
    """
    Analyse le spectre fréquentiel des états internes du SSM.

    Args:
        model: SLM_RLC
        input_ids: (1, L) séquence de test
        layer_idx: index du bloc HRB à analyser (-1 = dernier)
        plot: afficher le spectre (nécessite matplotlib)
        save_path: chemin de sauvegarde de la figure (optionnel)

    Returns:
        dict avec spectre + fréquences dominantes
    """
    hooks = []
    states: dict = {}

    def make_hook(name: str):
        def fn(module, input, output):
            states[name] = output.detach().cpu()
        return fn

    # Enregistrement du hook sur le SSM du bloc cible
    block = model.blocks[layer_idx]
    key = f"ssm_layer_{layer_idx}"
    h = block.ssm.register_forward_hook(make_hook(key))
    hooks.append(h)

    with torch.no_grad():
        _ = model(input_ids)

    for h in hooks:
        h.remove()

    if key not in states:
        return {}

    state = states[key][0]          # (L, d_model)
    L, d = state.shape

    # FFT sur la dimension temporelle
    spectrum = torch.fft.rfft(state, dim=0).abs()   # (L//2+1, d)
    freqs = torch.fft.rfftfreq(L)                   # (L//2+1,)

    # Fréquences dominantes (top-5 par dimension moyennée)
    mean_spectrum = spectrum.mean(dim=1)            # (L//2+1,)
    top5_idx = mean_spectrum.topk(min(5, len(mean_spectrum))).indices
    dominant_freqs = freqs[top5_idx].numpy()

    if plot:
        try:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(14, 4))
            axes[0].plot(freqs.numpy(), mean_spectrum.numpy())
            axes[0].set_title(f"Spectre moyen — couche {layer_idx}")
            axes[0].set_xlabel("Fréquence normalisée")
            axes[0].set_ylabel("Amplitude")
            for f in dominant_freqs:
                axes[0].axvline(x=f, color='r', alpha=0.5, linestyle='--')

            im = axes[1].imshow(spectrum.T.numpy(), aspect='auto', cmap='viridis')
            axes[1].set_title("Spectre par dimension d_model")
            axes[1].set_xlabel("Fréquence")
            axes[1].set_ylabel("Dimension")
            plt.colorbar(im, ax=axes[1])
            plt.tight_layout()

            out_path = save_path or f"spectral_analysis_layer_{layer_idx}.png"
            plt.savefig(out_path, dpi=150)
            plt.show()
            print(f"[spectral] Figure sauvegardée → {out_path}")
        except ImportError:
            print("[spectral] matplotlib non disponible — saut de la visualisation.")

    return {
        "dominant_frequencies": dominant_freqs,
        "mean_spectrum": mean_spectrum.numpy(),
        "frequencies": freqs.numpy(),
        "full_spectrum": spectrum.numpy(),
    }
