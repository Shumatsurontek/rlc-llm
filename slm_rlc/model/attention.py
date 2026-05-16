import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LocalAttention(nn.Module):
    """
    Attention causale à fenêtre locale (sliding window).
    Complexité : O(w·L·d) avec w << L.
    Composante capacitive C du circuit RLC : réactivité locale haute fréquence.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        window: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            y: (B, L, d_model)
        """
        B, L, d = x.shape

        qkv = self.qkv(x)                          # (B, L, 3d)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape vers multi-têtes
        q = rearrange(q, 'b l (h d) -> b h l d', h=self.n_heads)
        k = rearrange(k, 'b l (h d) -> b h l d', h=self.n_heads)
        v = rearrange(v, 'b l (h d) -> b h l d', h=self.n_heads)

        # Scores d'attention
        attn = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale  # (B, H, L, L)

        # Masque causal + fenêtre locale
        mask = torch.ones(L, L, device=x.device, dtype=torch.bool)
        mask = mask.tril()                          # causal
        mask = mask & mask.triu(-(self.window - 1)) # fenêtre locale

        attn = attn.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        # Remplace les NaN qui apparaissent quand toute une ligne est -inf (début de seq)
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.dropout(attn)

        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h l d -> b l (h d)')
        return self.out(out)
