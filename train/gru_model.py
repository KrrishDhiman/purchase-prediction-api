"""Small PyTorch GRU model for session purchase prediction (Version A & Version B).

Version A (use_history=False): session sequence + (hour, k) only.
Version B (use_history=True):  session sequence + (hour, k) + 6 user-history features.

Uses `pack_padded_sequence` so padded timesteps NEVER affect the hidden state or output.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class SessionGRU(nn.Module):
    def __init__(
        self,
        cat_vocab_size: int,
        event_emb_dim: int = 4,
        cat_emb_dim: int = 16,
        hidden_size: int = 32,
        head_dim: int = 32,
        dropout: float = 0.1,
        ctx_dim: int = 2,
        hist_dim: int = 6,
        use_history: bool = True,
    ) -> None:
        super().__init__()
        self.use_history = use_history
        self.event_emb = nn.Embedding(num_embeddings=4, embedding_dim=event_emb_dim, padding_idx=0)
        self.cat_emb = nn.Embedding(num_embeddings=cat_vocab_size, embedding_dim=cat_emb_dim, padding_idx=0)

        gru_in = event_emb_dim + cat_emb_dim + 2  # + log_price + log_gap
        self.gru = nn.GRU(
            input_size=gru_in,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        extra_dim = ctx_dim + (hist_dim if use_history else 0)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + extra_dim, head_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 1),
        )

    def forward(
        self,
        event_type: torch.Tensor,   # (B, T) int64
        category_idx: torch.Tensor, # (B, T) int64
        log_price: torch.Tensor,    # (B, T) float32
        log_gap: torch.Tensor,      # (B, T) float32
        lengths: torch.Tensor,      # (B,)   int64
        ctx: torch.Tensor,          # (B, 2) float32
        hist: torch.Tensor | None = None,  # (B, 6) float32
    ) -> torch.Tensor:
        e = self.event_emb(event_type)
        c = self.cat_emb(category_idx)
        num = torch.stack([log_price, log_gap], dim=-1)
        x = torch.cat([e, c, num], dim=-1)

        packed = pack_padded_sequence(
            x,
            lengths.to(dtype=torch.int64, device="cpu"),
            batch_first=True,
            enforce_sorted=False,
        )
        _, h_n = self.gru(packed)
        h = h_n[-1]  # (B, hidden_size)

        parts = [h, ctx]
        if self.use_history:
            if hist is None:
                raise ValueError("hist tensor is required when use_history=True")
            parts.append(hist)

        z = torch.cat(parts, dim=-1)
        logits = self.head(z).squeeze(-1)
        return logits
