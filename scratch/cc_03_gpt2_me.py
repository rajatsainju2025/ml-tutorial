import math
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"

amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

# -------------------------- 1. Data

text = """
A neural network learns by adjusting its weights to reduce a loss.
The gradient tells each weight which way to move, and the learning rate tells it how far.
Attention lets every token look back at the tokens before it and decide what matters.
A transformer stacks attention and small feed-forward layers, joined by residual paths.
Training is simple to write and hard to get right: check the data, check the loss,
check the gradients, and always look at what the model actually generates.
""" * 20

# Character level tokenizers: every unique character is one token.
chars = sorted(set(text))
stoi = {c:i for i, c in enumerate(chars)}
itos = {i:c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

# encode the whole corpus in one-long 1D tensor of token ids
data = torch.tensor(encode(text), dtype=torch.long)

# spliting training and val data
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split, block_size, batch_size):

    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,)) 
    X = torch.stack([d[i: i + block_size] for i in ix])
    y = torch.stack([d[i+1: i + 1 + block_size] for i in ix])
    return X.to(device), y.to(device)

# -------------------------- 2. Model

@dataclass
class GPTConfig:
    """Hyper-parameters of the model."""
    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
    bias: bool = True


class CausalSelfAttention(nn.Module):
    """Implement Multi-head self-attention where ach token can look after itself and earlier tokens."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head, self.n_embd = cfg.n_head, cfg.n_embd

        # Defining the parameters for the causal self attention neural network.
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_SCALE = True # so that GPT._init_weights gives it a smaller init

        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # lower traingular mask positions
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view([1, 1, cfg.block_size, cfg.block_size]), persistent=False)


    def forward(self, x, use_sdpa=False):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2) # project every token to q, k, v; and the split to 3C output into (B, T, C) tensors.
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if use_sdpa:
            """Using Pytorch's built-in flash FlashAttention kernel."""
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                dropout_p=self.attn_drop if self.training else 0.0)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = self.attn_drop(F.softmax(att, dim=-1))
            y = att @ v

        # Undo the head split: (B, h, T, d_head) -> (B, T, h, d_head) -> (B, T, C).
        y = y.transpose(1, 2).contiguous().view(B, T, C)    # re-merge heads

        # Mix information across heads with the outpout projection
        return self.resid_drop(self.c_proj(y))

class MLP(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_SCALE = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.gelu(self.c_fc(x)) # X comes as (B, T, C)
        x = self.drop(self.c_proj(x))
        return x

class Block(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.n_layer = cfg.n_layer
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x)) # communicate across tokens
        x = x + self.mlp(self.ln_2(x)) # computer per token
        return x


class GPT(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
            ln_f=nn.LayerNorm(cfg.n_embd),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # weight tying step
        self.lm_head.weight = self.transformer.wte.weight

        # recursively call _init_weights on every sub-module to set to GPT-2-style initial weights
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if getattr(m, "RESIDUAL_SCALE", False):
                std *= (2 * cfg.n_layer) ** -0.5
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias) # biases start at zero
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02) # parameter, mean, std dev
        # LayerNorm keeps PyTorch's default init (weight=1, bias=0), i.e. starts as plain normalisation.
        

    def forward(self, idx, targets=None):
        """idx: (B, T) token ids. targets: optional (B, T) next-token ids.
                Returns logits (B, T, V) and the mean cross-entropy loss (or None)."""
        B, T = idx.shape
        assert T <= self.cfg.block_size
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        # pass through all the transformer block in order
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x)) # (B, T, vocab)

        loss = None
        if targets is not None:
            # cross_entropy expects (N, V) logits and (N,) class ids, so flatten B and T together: every position in every sequence is one classification example ("which token is next?").
            loss = F.cross_entropy(logits.view(-1 , logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, lr, weight_decay):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        param_groups = [{"params": decay, "weight_decay": weight_decay},
                        {"params": no_decay, "weight_decay": 0.0}]
        optim = torch.optim.Adam(param_groups, lr=lr, betas=(0.90, 0.95), eps=1e-8)
        return optim

# Let's create a test data
cfg = GPTConfig(vocab_size=len(chars), block_size=64, n_layer=4, n_head=4, n_embd=128, dropout=0.1)
model = GPT(cfg).to(device)
print(f"Total model params: {sum(p.numel() for p in model.parameters())}.")

xb, yb = get_batch("train", cfg.block_size, 32)
print(xb.shape, yb.shape)
print(f"init loss {model(xb, yb)[1].item():.3f}  (expected ~ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.3f})")

# Training paramters
MAX_STEPS, WARMUP, BATCH, LR = 10000, 100, 32, 3e-3
optimizer = model.configure_optimizers(lr=LR, weight_decay=0.1)

def lr_lambda(step):

    if step < WARMUP:
        return (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, MAX_STEPS - WARMUP)
    # 0.5 * (1 + cos(pi * progress)) goes 1 -> 0; rescale so the multiplier goes 1.0 -> 0.1.
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

@torch.inference_mode()
def estimate_loss(iters=20):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = [model(*get_batch(split, cfg.block_size, BATCH))[1].item() for _ in range(iters)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

model.train()
t0 = time.time()
for step in range(MAX_STEPS + 1):
    # Every 250 steps, report train/val loss and the current learning rate.
    # If val loss starts rising while train keeps falling, the model is overfitting.
    if step % 100 == 0:
        L = estimate_loss()
        print(f"step {step:5d} | train {L['train']:.4f} | val {L['val']:.4f} | "
                f"lr {scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s")
    if step == MAX_STEPS:
        break

    xb, yb = get_batch("train", cfg.block_size, BATCH)
    with amp:
        _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
