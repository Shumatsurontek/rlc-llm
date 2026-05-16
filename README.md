# SLM-RLC/SSM — Architecture Résonante Locale

> **Small Language Model hybride inspiré des systèmes dynamiques RLC.**
> Entraînable localement sur Apple Silicon, combinant SSM sélectif, filtrage spectral appris et attention locale dans un paradigme de cognition fréquentielle.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/backend-PyTorch%202.x-orange.svg)](https://pytorch.org)
[![Apple Silicon](https://img.shields.io/badge/hardware-Apple%20Silicon%20MPS-black.svg)](https://apple.com/silicon)
[![bf16](https://img.shields.io/badge/precision-bfloat16-green.svg)]()
[![Tests](https://img.shields.io/badge/tests-30%2F30%20passing-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)]()

---

## Statut du Projet

| Composant | Statut |
|-----------|--------|
| Architecture HRB (SSM + FreqGate + LocalAttn + EnergyReg + MoE) | ✅ Implémenté |
| Spectral Positional Encoding | ✅ Implémenté |
| Loss composite (CE + Dissipation + MoE + Energy) | ✅ Implémenté |
| Tests unitaires (30/30) | ✅ Passent |
| Tokenizer SentencePiece 32k | ✅ Entraîné sur WikiText-103 |
| Dataset WikiText-103 | ✅ Téléchargé |
| Entraînement V1 (50M) | 🔄 En cours |
| Entraînement V2 (150M) | ⏳ Planifié |
| Entraînement V3 (500M+) | ⏳ Planifié |

---

## 1. Vue d'ensemble

SLM-RLC est un modèle de langage compact (~50M paramètres en V1) fondé sur une architecture **Hybrid Resonant Block (HRB)** qui combine :

- **SSM (State Space Model)** — récurrence efficace type Mamba pour la mémoire longue portée
- **FrequencyGate** — filtrage spectral appris pour isoler les fréquences sémantiques pertinentes
- **Local Attention** — attention fenêtrée (window=64) pour la cohérence locale
- **EnergyRegulator** — contrainte dissipative contrôlant le rayon spectral de la matrice d'état
- **MoE (Mixture of Experts)** — routage sparse pour la spécialisation des sous-réseaux

L'objectif est d'atteindre des performances compétitives (perplexité WikiText-103 < 30) avec un budget calcul réduit grâce à la structure hybride et à la régularisation énergétique.

---

## 2. Architecture

### 2.1 HybridResonantBlock (HRB)

Chaque couche HRB enchaîne dans l'ordre :

```
x → SSM → FrequencyGate → LocalAttention → EnergyRegulator → MoE → x′
```

avec des connexions résiduelles et une normalisation RMSNorm entre chaque module.

### 2.2 SSM — State Space Model

Le SSM implémente la récurrence discrète :

```
h_t = A · h_{t-1} + B · x_t
y_t = C · h_t + D · x_t
```

La matrice `A` est contrainte dans le disque unité via `tanh` scalé par `stability_rho` (défaut 0.99) pour garantir la stabilité.

### 2.3 FrequencyGate

Le FrequencyGate applique une FFT 1D sur la séquence, apprend des masques de bandes fréquentielles (`n_freq_bands=4`), puis reconstruit via IFFT. Cela permet de filtrer les composantes haute fréquence (bruit) tout en préservant les structures basse fréquence (sémantique).

### 2.4 Local Attention

Attention multi-têtes avec masque de fenêtre locale (`attn_window=64`). Chaque token n'attende que les `attn_window` tokens précédents, réduisant la complexité de O(n²) à O(n·w).

### 2.5 EnergyRegulator

Module de contrôle du rayon spectral de la matrice `A` du SSM. Il applique une pénalité soft lorsque le rayon spectral dépasse `r_target` (défaut 0.7), encourageant la dissipation d'énergie et évitant les instabilités d'entraînement.

### 2.6 MoE — Mixture of Experts

Router top-k sparse (`n_experts=4`, `k_experts=1`) avec load balancing loss pour éviter l'effondrement vers un seul expert.

### 2.7 Spectral Positional Encoding

Encodage positionnel basé sur des sinusoïdes spectrales (similaire au RoPE mais dans l'espace fréquentiel), projeté dans l'espace `d_model`.

---

## 3. Loss Composite

La loss totale combine quatre termes :

```
L = L_CE + λ_energy · L_energy + μ_dissipation · L_dissipation + ν_moe · L_moe
```

| Terme | Rôle | Poids défaut |
|-------|------|-------------|
| `L_CE` | Cross-entropy LM standard | 1.0 |
| `L_energy` | Régularisation énergie SSM | 1e-3 |
| `L_dissipation` | Contrainte dissipative EnergyRegulator | 1e-3 |
| `L_moe` | Load balancing MoE | 1e-2 |

---

## 4. Configurations

| Version | d_model | n_layers | Paramètres | Cible |
|---------|---------|----------|-----------|-------|
| V1 | 256 | 8 | ~50M | Baseline WikiText-103 |
| V2 | 512 | 16 | ~150M | Perplexité < 25 |
| V3 | 1024 | 32 | ~500M+ | Production |

---

## 5. Installation

### Prérequis

- Python 3.11+
- macOS avec Apple Silicon (MPS) ou Linux (CUDA)
- `uv` (recommandé) ou `pip`

### Setup

```bash
# Clone
git clone https://github.com/Shumatsurontek/slm-rlc.git
cd slm-rlc

# Environnement virtuel avec uv (recommandé)
uv venv --python 3.11 .venv
source .venv/bin/activate

# Dépendances
uv pip install -e ".[dev]"

# Vérifier MPS (Apple Silicon)
python -c "import torch; print(torch.backends.mps.is_available())"
# → True si Apple Silicon détecté
```

---

## 6. Quickstart

```python
import torch
from slm_rlc import SLM_RLC
from slm_rlc.config import ModelConfig

# Config V1 (50M)
cfg = ModelConfig(
    vocab_size=32000,
    d_model=256,
    n_layers=8,
    d_state=16,
    n_heads=8,
    attn_window=64,
    n_experts=4,
    k_experts=1,
)

model = SLM_RLC(cfg)
print(f"Paramètres : {model.num_parameters() / 1e6:.1f}M")

# Forward pass
ids = torch.randint(0, cfg.vocab_size, (2, 128))
logits = model(ids)
print(f"Logits shape : {logits.shape}")  # → (2, 128, 32000)
```

---

## 7. Tokenizer

Le tokenizer SentencePiece BPE (`vocab_size=32000`) est entraîné sur WikiText-103.

```bash
# Entraîner le tokenizer (déjà fait)
python -c "
import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input='data/wikitext103_train.txt',
    model_prefix='tokenizer/spm_32k',
    vocab_size=32000,
    model_type='bpe',
    character_coverage=0.9995,
    pad_id=3, bos_id=1, eos_id=2, unk_id=0,
    num_threads=8,
    input_sentence_size=5000000,
    shuffle_input_sentence=True,
)
"
```

```python
from slm_rlc.data.tokenizer import SentencePieceTokenizer

tok = SentencePieceTokenizer('tokenizer/spm_32k.model')
print('vocab_size:', tok.vocab_size)  # → 32000

ids = tok.encode('Hello, world!')
text = tok.decode(ids)
```

---

## 8. Données

Le dataset utilisé est **WikiText-103** (~515 MB texte brut).

```
data/
  wikitext103_train.txt       # ~515 MB
  wikitext103_validation.txt
  wikitext103_test.txt
```

Le `TextChunkDataset` lit le fichier texte, le tokenise et émet des chunks de taille `seq_length + 1` en streaming.

---

## 9. Entraînement

```bash
# Entraîner V1 sur WikiText-103
python scripts/train.py --config configs/v1_50m.yaml

# Avec overrides Hydra-style
python scripts/train.py --config configs/v1_50m.yaml \
    training.lr=5e-4 \
    training.batch_size=16

# Suivre les logs
tail -f logs/train_v1.log
```

### Config V1 (`configs/v1_50m.yaml`)

```yaml
model:
  vocab_size: 32000
  d_model: 256
  n_layers: 8
  d_state: 16
  n_heads: 8
  attn_window: 64
  n_experts: 4
  k_experts: 1

training:
  lr: 3e-4
  warmup_steps: 500
  max_steps: 10000
  batch_size: 8
  grad_accumulation: 4
  seq_length: 256

data:
  dataset_path: data/wikitext103_train.txt
  tokenizer_path: tokenizer/spm_32k.model
```

### Suivi W&B (offline)

```bash
# Synchroniser les runs offline
wandb sync wandb/offline-run-*/
```

---

## 10. Notebooks

Le dossier `notebooks/` contient des notebooks complets pour l'exploration, le debug, l'evaluation et l'entrainement.

### 10.1 Notebooks recommandés

- `notebooks/01_quickstart_model.ipynb`
  - Charger la config V1, instancier `SLM_RLC`, afficher le nombre de paramètres.
  - Exécuter un forward pass sur des ids synthétiques et vérifier les shapes.

- `notebooks/02_generation_demo.ipynb`
  - Charger `checkpoints/v1/final.safetensors`.
  - Générer du texte avec variations `temperature`, `top_k`, `top_p`.
  - Comparer plusieurs prompts dans un tableau.

- `notebooks/03_perplexity_eval.ipynb`
  - Évaluer la perplexité sur `data/wikitext103_validation.txt`.
  - Tracer l'impact de `seq_length` et `stride`.

- `notebooks/04_spectral_analysis.ipynb`
  - Analyser les fréquences dominantes des états latents.
  - Visualiser les spectres par couche HRB.

- `notebooks/05_colab_train_v1.ipynb`
  - Workflow Google Colab (GPU) pour entraînement en conditions réelles.
  - Setup runtime, install deps, train, eval perplexité et génération.

### 10.2 Démarrage Jupyter

```bash
# Dans l'environnement virtuel du projet
source .venv/bin/activate

# Lancer JupyterLab
jupyter lab
```

### 10.3 Exécution Google Colab

Ouvrir directement le notebook Colab :

```text
https://colab.research.google.com/github/Shumatsurontek/rlc-llm/blob/main/notebooks/05_colab_train_v1.ipynb
```

Ce flux est inspiré des notebooks language modeling Hugging Face, puis adapté au pipeline SLM-RLC.

### 10.4 Réutiliser les scripts existants depuis notebook

Chaque notebook peut appeler les scripts CLI déjà présents :

```bash
python scripts/generate.py --checkpoint checkpoints/v1/final.safetensors --config configs/v1_50m.yaml --prompt "Le modèle résonant"
python scripts/eval.py --checkpoint checkpoints/v1/final.safetensors --config configs/v1_50m.yaml --dataset data/wikitext103_validation.txt
python scripts/spectral_analysis.py --checkpoint checkpoints/v1/final.safetensors --config configs/v1_50m.yaml --text "Analyse fréquentielle d'un état latent"
```

Cela permet de garder un workflow reproductible : prototypage dans notebook, puis exécution stable via scripts.

---

## 11. Structure du Projet

```
slm_rlc/
├── __init__.py
├── config.py                   # ModelConfig, TrainingConfig, DataConfig, SLMConfig
├── model/
│   ├── slm.py                  # SLM_RLC — modèle principal
│   ├── hrb.py                  # HybridResonantBlock
│   ├── ssm.py                  # State Space Model
│   ├── attention.py            # Local Attention
│   ├── freq_gate.py            # FrequencyGate
│   ├── energy.py               # EnergyRegulator
│   ├── moe.py                  # Mixture of Experts
│   ├── embeddings.py           # Spectral Positional Encoding
│   └── norms.py                # RMSNorm
├── data/
│   ├── tokenizer.py            # SentencePieceTokenizer
│   ├── dataset.py              # TextChunkDataset, build_dataloader
│   └── collator.py             # DataCollator
├── training/
│   ├── trainer.py              # Trainer (boucle principale)
│   ├── loss.py                 # Loss composite
│   └── checkpoint.py           # Save/load SafeTensors
├── eval/
│   └── perplexity.py           # Évaluation perplexité
└── utils/
    ├── mlx_utils.py            # get_device (MPS/CUDA/CPU), set_seed
    └── logging.py              # setup_wandb

configs/
├── v1_50m.yaml                 # V1 — 50M paramètres
└── v2_150m.yaml                # V2 — 150M paramètres (planifié)

scripts/
└── train.py                    # Entrypoint d'entraînement

notebooks/                      # Notebooks d'exploration, eval et Colab

tokenizer/
├── spm_32k.model               # Tokenizer BPE entraîné
├── spm_32k.vocab               # Vocabulaire
└── spm.model -> spm_32k.model  # Symlink défaut

data/
├── wikitext103_train.txt
├── wikitext103_validation.txt
└── wikitext103_test.txt

logs/
└── train_v1.log                # Logs d'entraînement V1

checkpoints/
└── v1/                         # Checkpoints SafeTensors
```

---

## 12. Tests

```bash
# Lancer tous les tests
pytest tests/ -v

# Tests avec coverage
pytest tests/ --cov=slm_rlc --cov-report=term-missing
```

Les 30 tests couvrent :
- Architecture HRB (forward pass, shapes)
- SSM (stabilité, récurrence)
- FrequencyGate (FFT/IFFT)
- EnergyRegulator (contrainte spectrale)
- MoE (routage, load balancing)
- Loss composite (tous les termes)
- Tokenizer (encode/decode)
- Config (sérialisation)

---

## 13. Feuille de Route

### V1 — 50M (en cours)
- [x] Architecture HRB complète
- [x] Tokenizer SentencePiece 32k
- [x] Dataset WikiText-103
- [x] Pipeline d'entraînement
- [ ] Convergence (perplexité cible < 40)
- [ ] Évaluation et benchmarks

### V2 — 150M (planifié)
- [ ] Scale-up architecture (d_model=512, n_layers=16)
- [ ] Optimisation DataLoader (streaming, cache)
- [ ] Distributed training
- [ ] Perplexité cible < 25

### V3 — 500M+ (planifié)
- [ ] Architecture finale production
- [ ] RLHF / alignement
- [ ] Déploiement

---

## 14. Contribuer

```bash
# Développement
git clone https://github.com/Shumatsurontek/slm-rlc.git
cd slm-rlc
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Avant de commiter
pytest tests/ -v
```

---

## Licence

MIT © Shumatsurontek
