from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from parts import init_weights, next_token_loss
from csa2 import CSA2
from mhc import HyperConnection, blend
from moe import MoE

@dataclass
class DSConfig:
    vocab: int = 16_384
    dim: int = 384
    encoder: tuple = ("window", "full", "reuse", "reuse")
    decoder: tuple = ("full", "reuse", "reindex", "reuse")
    heads: int = 8                               # attention
    head_dim: int = 64
    query_dim: int = 192
    window: int = 64
    top_k: int = 32
    pick_heads: int = 4                          # picker
    pick_dim: int = 32
    streams: int = 4                             # mHC
    experts: int = 8                             # MoE
    active: int = 2
    hidden: int = 256

class Layer(nn.Module):
    def __init__(self, c, mode, ratio):
        super().__init__()
        self.hc1, self.norm1 = HyperConnection(c), nn.RMSNorm(c.dim)
        self.hc2, self.norm2 = HyperConnection(c), nn.RMSNorm(c.dim)
        self.attn, self.moe = CSA2(c, mode, ratio), MoE(c)

    def forward(self, X, A, source, shared):
        def attend(x):
            x = self.norm1(x)
            return self.attn(x, x if source is None else source, shared)
        X, A = self.hc1(X, A, attend)
        return self.hc2(X, A, lambda x: self.moe(self.norm2(x)))

class DSV41(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.dim)
        self.encoder = nn.ModuleList(Layer(c, mode, 2) for mode in c.encoder)
        self.decoder = nn.ModuleList(Layer(c, mode, 1) for mode in c.decoder)
        self.source_norm, self.norm = nn.RMSNorm(c.dim), nn.RMSNorm(c.dim)
        init_weights(self)
        for m in self.modules():
            if isinstance(m, HyperConnection):
                m.start_simple()

    def forward(self, ids, targets=None):
        x = self.embed(ids)
        X = x[:, :, None].expand(-1, -1, self.c.streams, -1)
        A = torch.zeros_like(X[..., 0])
        A[..., 0] = 1                            # first step reads stream 0
        shared = {"loss": 0.0}
        for layer in self.encoder:
            X, A = layer(X, A, None, shared)
        source = self.source_norm(blend(A, X))   # CED: decoder memory
        for layer in self.decoder:
            X, A = layer(X, A, source, shared)
        logits = F.linear(self.norm(blend(A, X)), self.embed.weight)
        if targets is None:
            return logits
        return next_token_loss(logits, targets), shared["loss"]
