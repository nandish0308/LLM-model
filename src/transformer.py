"""
transformer.py  --  Custom Seq2Seq Transformer (Built from Scratch)

Architecture:  Encoder-Decoder Transformer (like original "Attention is All You Need")
Parameters:    ~15M  (configurable)
Framework:     Pure PyTorch — zero borrowed weights

Components built from scratch:
  - Sinusoidal Positional Encoding
  - Scaled Dot-Product Attention
  - Multi-Head Attention (with masking)
  - Position-wise Feed-Forward Network
  - Pre-LayerNorm Encoder Block
  - Pre-LayerNorm Decoder Block (with cross-attention)
  - Full Encoder Stack
  - Full Decoder Stack
  - IndiaLLM  (top-level Seq2Seq model)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# 1. Positional Encoding  (sinusoidal, fixed — not learned)
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Adds a fixed sinusoidal positional signal to the token embeddings.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build the (max_len, d_model) positional table once
        pe  = torch.zeros(max_len, d_model)  # (L, D)
        pos = torch.arange(0, max_len).unsqueeze(1).float()   # (L, 1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (D/2,)

        pe[:, 0::2] = torch.sin(pos * div)  # even dims → sin
        pe[:, 1::2] = torch.cos(pos * div)  # odd  dims → cos
        pe = pe.unsqueeze(0)  # (1, L, D) — batch dim

        # Register as buffer so it moves with .to(device) but is NOT a parameter
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x + positional_encoding  (same shape)
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Scaled Dot-Product Attention
# ─────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> torch.Tensor:
    """
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    Args:
        Q    : (batch, heads, seq_q, d_k)
        K    : (batch, heads, seq_k, d_k)
        V    : (batch, heads, seq_k, d_v)
        mask : optional bool tensor — True positions are MASKED (set to -inf)
    Returns:
        (batch, heads, seq_q, d_v)
    """
    d_k    = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))

    attn_weights = F.softmax(scores, dim=-1)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    return torch.matmul(attn_weights, V)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Multi-Head Attention
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention as in "Attention is All You Need".

    Projects Q, K, V h times with different linear projections,
    applies attention in parallel, then concatenates and projects.

    MHA(Q,K,V) = Concat(head_1,...,head_h) W^O
    head_i     = Attention(Q W_i^Q, K W_i^K, V W_i^V)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_k       = d_model // num_heads   # dim per head

        # Projection matrices  (all in one Linear for efficiency)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)

        # Weight initialisation
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.xavier_uniform_(self.W_o.weight)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq, d_model)  →  (batch, heads, seq, d_k)"""
        B, T, _ = x.shape
        x = x.view(B, T, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (B, H, T, d_k)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, heads, seq, d_k)  →  (batch, seq, d_model)"""
        B, H, T, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(B, T, self.d_model)

    def forward(
        self,
        query  : torch.Tensor,
        key    : torch.Tensor,
        value  : torch.Tensor,
        mask   : Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        Q = self.split_heads(self.W_q(query))
        K = self.split_heads(self.W_k(key))
        V = self.split_heads(self.W_v(value))

        out = scaled_dot_product_attention(Q, K, V, mask, self.attn_dropout)
        out = self.merge_heads(out)
        return self.W_o(out)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Position-wise Feed-Forward Network
# ─────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2

    Two linear layers with a GELU activation (smoother than ReLU).
    Inner dimension is typically 4x the model dimension.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        # Initialise
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Encoder Block  (Pre-LayerNorm for training stability)
# ─────────────────────────────────────────────────────────────────────────────

class EncoderBlock(nn.Module):
    """
    One Transformer Encoder layer:
      x = x + MHA(LayerNorm(x), mask=src_key_padding_mask)
      x = x + FFN(LayerNorm(x))
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff   = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(
        self,
        x            : torch.Tensor,
        src_pad_mask : Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention  (Pre-LayerNorm)
        normed = self.norm1(x)
        x = x + self.drop(self.attn(normed, normed, normed, src_pad_mask))
        # Feed-forward    (Pre-LayerNorm)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 6. Decoder Block
# ─────────────────────────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    """
    One Transformer Decoder layer:
      x = x + MaskedMHA(LayerNorm(x))          ← causal self-attention
      x = x + CrossMHA(LayerNorm(x), enc_out)  ← cross-attention
      x = x + FFN(LayerNorm(x))
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff         = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(
        self,
        x            : torch.Tensor,
        enc_out      : torch.Tensor,
        tgt_mask     : Optional[torch.Tensor] = None,   # causal mask
        src_pad_mask : Optional[torch.Tensor] = None,   # encoder padding
        tgt_pad_mask : Optional[torch.Tensor] = None,   # decoder padding
    ) -> torch.Tensor:
        # 1. Masked causal self-attention
        normed = self.norm1(x)
        x = x + self.drop(self.self_attn(normed, normed, normed, tgt_mask))

        # 2. Cross-attention (query=decoder, key/value=encoder)
        normed = self.norm2(x)
        x = x + self.drop(self.cross_attn(normed, enc_out, enc_out, src_pad_mask))

        # 3. Feed-forward
        x = x + self.drop(self.ff(self.norm3(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 7. Full Encoder
# ─────────────────────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size : int,
        d_model    : int,
        num_heads  : int,
        num_layers : int,
        d_ff       : int,
        max_len    : int,
        pad_id     : int,
        dropout    : float = 0.1,
    ):
        super().__init__()
        self.pad_id    = pad_id
        self.d_model   = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        self.layers    = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        nn.init.normal_(self.embedding.weight, mean=0, std=d_model ** -0.5)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: (batch, src_len)  token IDs
        Returns:
            enc_out: (batch, src_len, d_model)
        """
        # Build padding mask: True where PAD (will be filled with -inf)
        pad_mask = (src == self.pad_id).unsqueeze(1).unsqueeze(2)
        # shape: (B, 1, 1, src_len)  →  broadcasts to (B, H, tgt_len, src_len)

        x = self.pos_enc(self.embedding(src) * math.sqrt(self.d_model))

        for layer in self.layers:
            x = layer(x, pad_mask)

        return self.norm(x)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Full Decoder
# ─────────────────────────────────────────────────────────────────────────────

class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size : int,
        d_model    : int,
        num_heads  : int,
        num_layers : int,
        d_ff       : int,
        max_len    : int,
        pad_id     : int,
        dropout    : float = 0.1,
    ):
        super().__init__()
        self.pad_id    = pad_id
        self.d_model   = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        self.layers    = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        nn.init.normal_(self.embedding.weight, mean=0, std=d_model ** -0.5)

    @staticmethod
    def _causal_mask(size: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular mask that prevents attending to future tokens."""
        return torch.triu(
            torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1
        ).unsqueeze(0).unsqueeze(0)  # (1, 1, size, size)

    def forward(
        self,
        tgt     : torch.Tensor,
        enc_out : torch.Tensor,
        src     : torch.Tensor,   # needed to rebuild src padding mask
    ) -> torch.Tensor:
        """
        Args:
            tgt     : (batch, tgt_len)
            enc_out : (batch, src_len, d_model)
            src     : (batch, src_len)  — for masking PADs in encoder
        Returns:
            (batch, tgt_len, d_model)
        """
        device = tgt.device
        tgt_len = tgt.size(1)

        # Causal mask for decoder self-attention
        causal = self._causal_mask(tgt_len, device)

        # Combine causal + padding for decoder self-attention
        tgt_pad = (tgt == self.pad_id).unsqueeze(1).unsqueeze(2)
        tgt_mask = causal | tgt_pad  # (B, 1, T, T)

        # Encoder padding mask for cross-attention
        src_pad_mask = (src == self.pad_id).unsqueeze(1).unsqueeze(2)

        x = self.pos_enc(self.embedding(tgt) * math.sqrt(self.d_model))

        for layer in self.layers:
            x = layer(x, enc_out, tgt_mask, src_pad_mask)

        return self.norm(x)


# ─────────────────────────────────────────────────────────────────────────────
# 9. IndiaLLM  —  Top-level Seq2Seq Model
# ─────────────────────────────────────────────────────────────────────────────

class IndiaLLM(nn.Module):
    """
    Full Encoder-Decoder Transformer for the India States Q&A task.

    Input  (src_ids) : tokenized question
    Output (tgt_ids) : tokenized answer

    The output projection ties weights with the decoder embedding
    (weight tying reduces params and improves generalisation).

    Default hyperparameters:
      d_model=512, num_heads=8, num_layers=4+4, d_ff=2048, vocab_size=8000
    """

    def __init__(
        self,
        vocab_size    : int,
        d_model       : int   = 512,
        num_heads     : int   = 8,
        num_enc_layers: int   = 4,
        num_dec_layers: int   = 4,
        d_ff          : int   = 2048,
        max_len       : int   = 128,
        pad_id        : int   = 0,
        dropout       : float = 0.1,
    ):
        super().__init__()
        self.pad_id = pad_id

        self.encoder = Encoder(
            vocab_size, d_model, num_heads,
            num_enc_layers, d_ff, max_len, pad_id, dropout,
        )
        self.decoder = Decoder(
            vocab_size, d_model, num_heads,
            num_dec_layers, d_ff, max_len, pad_id, dropout,
        )
        # Output linear: projects d_model → vocab_size
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share decoder embedding ↔ output projection
        self.output_proj.weight = self.decoder.embedding.weight

        self._log_params()

    def forward(
        self,
        src : torch.Tensor,
        tgt : torch.Tensor,
    ) -> torch.Tensor:
        """
        Teacher-forcing forward pass (used during training).

        Args:
            src : (batch, src_len)  — encoder input token IDs
            tgt : (batch, tgt_len)  — decoder input token IDs
                  (shifted right: [BOS, t1, t2, ...])
        Returns:
            logits: (batch, tgt_len, vocab_size)
        """
        enc_out = self.encoder(src)                     # (B, src_len, D)
        dec_out = self.decoder(tgt, enc_out, src)       # (B, tgt_len, D)
        logits  = self.output_proj(dec_out)              # (B, tgt_len, V)
        return logits

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        """Encode a source sequence (used at inference time)."""
        return self.encoder(src)

    def decode_step(
        self,
        tgt     : torch.Tensor,
        enc_out : torch.Tensor,
        src     : torch.Tensor,
    ) -> torch.Tensor:
        """Single decoder forward pass — returns logits for next token."""
        dec_out = self.decoder(tgt, enc_out, src)
        return self.output_proj(dec_out)

    def _log_params(self):
        total = sum(p.numel() for p in self.parameters())
        print(
            f"  [IndiaLLM] Model built. "
            f"Parameters: {total:,}  "
            f"({total/1e6:.1f}M)"
        )

    @staticmethod
    def from_config(cfg: dict, vocab_size: int) -> "IndiaLLM":
        """Build model from a config dict (matches .env keys)."""
        return IndiaLLM(
            vocab_size     = vocab_size,
            d_model        = int(cfg.get("embed_dim",           512)),
            num_heads      = int(cfg.get("num_heads",           8)),
            num_enc_layers = int(cfg.get("num_encoder_layers",  4)),
            num_dec_layers = int(cfg.get("num_decoder_layers",  4)),
            d_ff           = int(cfg.get("ff_dim",              2048)),
            max_len        = int(cfg.get("max_seq_len",         128)),
            dropout        = float(cfg.get("dropout",           0.1)),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(model: IndiaLLM, optimizer, epoch: int, loss: float,
                    path: str) -> None:
    torch.save({
        "epoch"           : epoch,
        "model_state_dict": model.state_dict(),
        "optim_state_dict": optimizer.state_dict(),
        "loss"            : loss,
    }, path)


def load_checkpoint(model: IndiaLLM, optimizer, path: str, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optim_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state_dict"])
    return ckpt["epoch"], ckpt.get("loss", None)


if __name__ == "__main__":
    # Quick architecture sanity check
    model = IndiaLLM(vocab_size=8000)
    src   = torch.randint(0, 8000, (2, 30))   # batch=2, seq=30
    tgt   = torch.randint(0, 8000, (2, 20))   # batch=2, seq=20
    out   = model(src, tgt)
    print(f"Output shape: {out.shape}")        # (2, 20, 8000)
