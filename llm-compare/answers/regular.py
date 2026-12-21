from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from parts import linear, rope, split_heads, SwiGLU, init_weights, next_token_loss

@dataclass
class RegularConfig:
    vocab: int = 16_384
    dim: int = 512
    hidden: int = 1408
    layers: int = 8
    heads: int = 8
    kv_heads: int = 4

class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        kv_dim = c.dim // c.heads * c.kv_heads
        self.q = linear(c.dim, c.dim)
        self.k = linear(c.dim, kv_dim)
        self.v = linear(c.dim, kv_dim)
        self.out = linear(c.dim, c.dim)

    def forward(self, x):
        c, pos = self.c, torch.arange(x.size(1), device=x.device)
        q = rope(split_heads(self.q(x), c.heads), pos)
        k = rope(split_heads(self.k(x), c.kv_heads), pos)
        v = split_heads(self.v(x), c.kv_heads)
        share = c.heads // c.kv_heads            # each k, v serves 2 heads
        k, v = k.repeat_interleave(share, 1), v.repeat_interleave(share, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).flatten(-2))

class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.attn = nn.RMSNorm(c.dim), Attention(c)
        self.norm2, self.mlp = nn.RMSNorm(c.dim), SwiGLU(c.dim, c.hidden)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class Regular(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Embedding(c.vocab, c.dim)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.dim)
        init_weights(self)

    def forward(self, ids, targets=None):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x)
        logits = F.linear(self.norm(x), self.embed.weight)
        if targets is None:
            return logits
        return next_token_loss(logits, targets), 0.0
