import torch
import torch.nn as nn
import torch.nn.functional as F
from parts import linear, SwiGLU

class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.active = c.active
        self.router = linear(c.dim, c.experts)
        self.shared = SwiGLU(c.dim, c.hidden)
        self.experts = nn.ModuleList(
            SwiGLU(c.dim, c.hidden) for _ in range(c.experts))
        self.register_buffer("bias", torch.zeros(c.experts))

    def forward(self, x):
        flat = x.flatten(0, 1)                   # (tokens, dim)
        score = F.softplus(self.router(flat).float()).sqrt()
        chosen = (score + self.bias).topk(self.active).indices
        weight = score.gather(-1, chosen)
        weight = weight / weight.sum(-1, keepdim=True)

        out = self.shared(flat)                  # every token uses this one
        for i, expert in enumerate(self.experts):
            token, slot = (chosen == i).nonzero(as_tuple=True)
            y = weight[token, slot, None] * expert(flat[token])
            out = out.index_add(0, token, y.type_as(out))

        if self.training:
            self.balance(chosen)
        return out.view_as(x)

    @torch.no_grad()
    def balance(self, chosen):                   # help experts with too little work
        load = torch.bincount(chosen.flatten(), minlength=len(self.bias)).float()
        self.bias += 0.001 * torch.sign(load.mean() - load)
