"""
Transformer Completo em PyTorch (nn.Module)

Baseado na arquitetura construída no Laboratório 04 (NumPy),
agora convertida para PyTorch para permitir backpropagation e treinamento.

Componentes (mesma estrutura do Lab 04):
  - Scaled Dot-Product Attention
  - Multi-Head Attention
  - Feed-Forward Network (FFN)
  - Add & Norm (Conexão Residual + LayerNorm)
  - Positional Encoding (sinusoidal)
  - EncoderBlock / DecoderBlock empilháveis
  - Projeção Linear final para vocabulário
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# =============================================================================
# Positional Encoding (sinusoidal — mesma fórmula do Lab 04)
# PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
# PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
# =============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        PE = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.pow(10000.0, torch.arange(0, d_model, 2).float() / d_model)

        PE[:, 0::2] = torch.sin(position / div_term)
        PE[:, 1::2] = torch.cos(position / div_term)

        # Registrar como buffer (não é parâmetro treinável)
        self.register_buffer("pe", PE.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


# =============================================================================
# Scaled Dot-Product Attention (mesma equação do Lab 04)
# Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
# =============================================================================
class ScaledDotProductAttention(nn.Module):
    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V)
        return output


# =============================================================================
# Multi-Head Attention (mesma lógica do Lab 04 / Lab P2)
# =============================================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention()

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        # Projeções lineares e reshape para múltiplas cabeças
        Q = self.W_Q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)  # expandir para num_heads

        output = self.attention(Q, K, V, mask)

        # Concatenar cabeças
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.W_O(output)


# =============================================================================
# Feed-Forward Network (mesma estrutura do Lab 04)
# FFN(x) = ReLU(xW1 + b1)W2 + b2
# =============================================================================
class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


# =============================================================================
# Encoder Block (mesma estrutura do Lab 04)
# Fluxo: X → Self-Attention → Add&Norm → FFN → Add&Norm → Z
# =============================================================================
class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForwardNetwork(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, src_mask=None):
        # Sublayer 1: Self-Attention + Add & Norm
        attn_out = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + attn_out)

        # Sublayer 2: FFN + Add & Norm
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


# =============================================================================
# Decoder Block (mesma estrutura do Lab 04)
# Fluxo: Y → Masked Self-Attn → Add&Norm → Cross-Attn(Z) → Add&Norm → FFN → Add&Norm
# =============================================================================
class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.masked_self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForwardNetwork(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, y, encoder_out, tgt_mask=None, src_mask=None):
        # Sublayer 1: Masked Self-Attention
        masked_attn_out = self.masked_self_attn(y, y, y, tgt_mask)
        y = self.norm1(y + masked_attn_out)

        # Sublayer 2: Cross-Attention (Q do decoder, K e V do encoder)
        cross_attn_out = self.cross_attn(y, encoder_out, encoder_out, src_mask)
        y = self.norm2(y + cross_attn_out)

        # Sublayer 3: FFN
        ffn_out = self.ffn(y)
        y = self.norm3(y + ffn_out)
        return y


# =============================================================================
# Transformer Completo (Encoder + Decoder + Embeddings + Projeção Final)
# =============================================================================
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=128,
                 num_heads=4, d_ff=512, n_layers=2, max_len=512, pad_idx=0):
        super().__init__()

        self.pad_idx = pad_idx
        self.d_model = d_model

        # Embeddings
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)

        # Positional Encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        # Encoder Stack (N camadas)
        self.encoder_layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff) for _ in range(n_layers)
        ])

        # Decoder Stack (N camadas)
        self.decoder_layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff) for _ in range(n_layers)
        ])

        # Projeção Linear final → vocabulário
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

    def create_src_mask(self, src):
        # Máscara de padding: 1 onde não é padding, 0 onde é padding
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, src_len)

    def create_tgt_mask(self, tgt):
        batch_size, tgt_len = tgt.shape
        # Máscara de padding
        pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, tgt_len)
        # Máscara causal (triangular inferior)
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device)).bool()
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(1)  # (1, 1, tgt_len, tgt_len)
        return pad_mask & causal_mask

    def encode(self, src, src_mask):
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, encoder_out, tgt_mask, src_mask):
        y = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        y = self.pos_encoding(y)
        for layer in self.decoder_layers:
            y = layer(y, encoder_out, tgt_mask, src_mask)
        return y

    def forward(self, src, tgt):
        """
        Forward pass completo: Encoder → Decoder → Projeção Linear.

        Parâmetros:
            src: IDs da sequência fonte    — shape (batch, src_len)
            tgt: IDs da sequência destino  — shape (batch, tgt_len)

        Retorna:
            logits: shape (batch, tgt_len, tgt_vocab_size)
        """
        src_mask = self.create_src_mask(src)
        tgt_mask = self.create_tgt_mask(tgt)

        # Encoder
        encoder_out = self.encode(src, src_mask)

        # Decoder
        decoder_out = self.decode(tgt, encoder_out, tgt_mask, src_mask)

        # Projeção para vocabulário (logits, sem softmax — CrossEntropyLoss faz isso)
        logits = self.output_projection(decoder_out)
        return logits
