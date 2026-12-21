import torch
import torch.nn as nn
import torch.nn.functional as F
from parts import linear, rope, split_heads

def half_rope(x, pos, sign=1):                   # rotate only the second half
    a, b = x.chunk(2, -1)
    return torch.cat((a, rope(b, pos, sign)), -1)

class Memory(nn.Module):
    """Merge every `ratio` tokens into one shared entry."""
    def __init__(self, c, ratio):
        super().__init__()
        self.ratio = ratio
        self.kv, self.gate = linear(c.dim, c.head_dim), linear(c.dim, c.head_dim)
        self.norm = nn.RMSNorm(c.head_dim)
        self.key = linear(c.head_dim, c.pick_dim)
        self.key_norm = nn.RMSNorm(c.pick_dim)

    def forward(self, h):
        n = h.size(1) // self.ratio              # drop an unfinished group
        h = h[:, : n * self.ratio].unflatten(1, (n, self.ratio))
        entry = self.norm((self.gate(h).softmax(2) * self.kv(h)).sum(2))
        key = self.key_norm(self.key(entry.detach()))
        pos = torch.arange(n, device=h.device) * self.ratio
        return half_rope(entry, pos), half_rope(key, pos)

class Picker(nn.Module):
    """Score every entry cheaply, then keep the best few."""
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q = linear(c.query_dim, c.pick_heads * c.pick_dim)
        self.weight = linear(c.dim, c.pick_heads)

    def forward(self, x, query, key, ratio):
        c, n = self.c, key.size(1)
        pos = torch.arange(x.size(1), device=x.device)
        q = half_rope(split_heads(self.q(query), c.pick_heads), pos)
        match = F.relu(q @ key[:, None].transpose(-1, -2))
        weight = self.weight(x).transpose(1, 2)[..., None]
        score = (weight * match).sum(1).float() / (c.pick_heads * c.pick_dim) ** 0.5

        ready = (pos + 1) // ratio               # entries finished so far
        ok = torch.arange(n, device=x.device) < ready[:, None]
        score = score.masked_fill(~ok, -1e9)
        best = score.topk(min(c.top_k, n)).indices
        pick = torch.zeros_like(score, dtype=torch.bool).scatter(-1, best, True)
        return score, pick & ok

def picker_loss(score, pick, target):            # copy what real attention liked
    target = target * pick
    target = target / target.sum(-1, keepdim=True).clamp(min=1e-9)
    guess = score.masked_fill(~pick, -1e9).log_softmax(-1)
    return (target * ((target + 1e-9).log() - guess)).sum(-1).mean()

class CSA2(nn.Module):
    """mode: window (no memory), full (build + pick), reindex (pick), reuse (neither)"""
    def __init__(self, c, mode, ratio):
        super().__init__()
        self.c, self.mode, self.ratio = c, mode, ratio
        self.down, self.norm = linear(c.dim, c.query_dim), nn.RMSNorm(c.query_dim)
        self.q = linear(c.query_dim, c.heads * c.head_dim)
        self.kv, self.kv_norm = linear(c.dim, c.head_dim), nn.RMSNorm(c.head_dim)
        self.out = linear(c.heads * c.head_dim, c.dim)
        self.sink = nn.Parameter(torch.zeros(c.heads))     # room to attend to nothing
        self.picks = mode in ("full", "reindex")
        if mode == "full":
            self.memory = Memory(c, ratio)
        if self.picks:
            self.picker = Picker(c)

    def forward(self, x, source, shared):
        c, (B, T, _) = self.c, x.shape
        pos = torch.arange(T, device=x.device)
        query = self.norm(self.down(x))
        q = half_rope(split_heads(self.q(query), c.heads), pos)

        # 1. recent tokens (one vector is both key and value)
        kv = half_rope(self.kv_norm(self.kv(x)), pos)
        age = pos[:, None] - pos
        see = ((age >= 0) & (age < c.window)).expand(B, T, T)

        # 2. shared memory
        if self.mode == "full":
            shared["entry"], shared["key"] = self.memory(source)
        if self.picks:
            score, shared["pick"] = self.picker(
                x.detach(), query.detach(), shared["key"], self.ratio)
        if self.mode != "window":
            kv = torch.cat((kv, shared["entry"]), 1)
            see = torch.cat((see, shared["pick"]), -1)

        # 3. normal attention over both
        logits = (q @ kv[:, None].transpose(-1, -2)).float() / c.head_dim ** 0.5
        logits = logits.masked_fill(~see[:, None], -1e9)
        sink = self.sink.view(1, -1, 1, 1).expand(B, -1, T, 1)
        prob = torch.cat((sink, logits), -1).softmax(-1)[..., 1:]
        if self.picks:
            target = prob[..., T:].sum(1).detach()
            shared["loss"] = shared["loss"] + picker_loss(score, shared["pick"], target)
        y = half_rope(prob.type_as(kv) @ kv[:, None], pos, sign=-1)
        return self.out(y.transpose(1, 2).flatten(-2))
