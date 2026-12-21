import torch
import torch.nn as nn
import torch.nn.functional as F

def linear(a, b):
    return nn.Linear(a, b, bias=False)

def split_heads(x, heads):                       # -> (batch, heads, time, dim)
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)

def rope(x, pos, sign=1):                        # x: (..., time, dim)
    dim = x.size(-1)
    freq = 10_000 ** (-torch.arange(0, dim, 2, device=x.device) / dim)
    angle = pos[:, None] * freq
    cos, sin = angle.cos(), angle.sin() * sign   # sign=-1 rotates back
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.stack((a * cos - b * sin, a * sin + b * cos), -1)
    return out.flatten(-2).type_as(x)

class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = linear(dim, hidden)
        self.up = linear(dim, hidden)
        self.down = linear(hidden, dim)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

def init_weights(model):
    for p in model.parameters():
        if p.dim() == 2:
            nn.init.normal_(p, std=0.02)

def next_token_loss(logits, targets):
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
