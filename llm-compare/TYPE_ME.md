# Typing guide: 34 small chunks

## How to learn a chunk

1. **Understand it.** Read what goes in, what comes out, and the cue.
2. **Look, hide, type.** Read the code, hide it, and type it from memory.
3. **Check it.** Run the check for that file, and fix what it shows.

The check needs a complete file. So start from a copy of the original, delete one chunk, and retype it:

```bash
cp answers/moe.py mine/       # then delete a chunk and retype it
python check.py moe
```

Once that works, delete two chunks, then three, until you can write the whole file.

**Keep the names in `__init__` the same.** The check matches weights by name.

## Progress

Two or three chunks a day is plenty. Retype yesterday's chunks before you start new ones.

| File | Chunks | Done |
|---|---|---|
| `parts.py` | 4 | [ ] [ ] [ ] [ ] |
| `regular.py` | 5 | [ ] [ ] [ ] [ ] [ ] |
| `train.py` | 5 | [ ] [ ] [ ] [ ] [ ] |
| `data.py` | 3 | [ ] [ ] [ ] |
| `moe.py` | 4 | [ ] [ ] [ ] [ ] |
| `mhc.py` | 3 | [ ] [ ] [ ] |
| `csa2.py` | 6 | [ ] [ ] [ ] [ ] [ ] [ ] |
| `dsv41.py` | 4 | [ ] [ ] [ ] [ ] |

---

## `parts.py`

Small tools that both models share.

### 1. `linear` and `split_heads`

- **In:** features
- **Out:** the same features, cut into heads
- **Cue:** **No bias. Cut, then swap.** Cut the last dimension into heads, then swap heads with time.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def linear(a, b):
    return nn.Linear(a, b, bias=False)

def split_heads(x, heads):                       # -> (batch, heads, time, dim)
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)
```

### 2. `rope`

- **In:** vectors and their positions
- **Out:** rotated vectors
- **Cue:** **Speed, angle, spin.** Make the speeds, multiply by position, then rotate pairs: `a cos - b sin`, `a sin + b cos`.

```python
def rope(x, pos, sign=1):                        # x: (..., time, dim)
    dim = x.size(-1)
    freq = 10_000 ** (-torch.arange(0, dim, 2, device=x.device) / dim)
    angle = pos[:, None] * freq
    cos, sin = angle.cos(), angle.sin() * sign   # sign=-1 rotates back
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.stack((a * cos - b * sin, a * sin + b * cos), -1)
    return out.flatten(-2).type_as(x)
```

### 3. `SwiGLU`

- **In:** one vector per token
- **Out:** one vector per token
- **Cue:** **Gate times up, then down.** Two layers go up, multiply them, one layer comes down.

```python
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = linear(dim, hidden)
        self.up = linear(dim, hidden)
        self.down = linear(hidden, dim)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))
```

### 4. `init_weights` and the loss

- **In:** a model; then guesses and answers
- **Out:** small random weights; then one number
- **Cue:** **Matrices get 0.02. Flatten, then compare.**

```python
def init_weights(model):
    for p in model.parameters():
        if p.dim() == 2:
            nn.init.normal_(p, std=0.02)

def next_token_loss(logits, targets):
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
```

**Check:** `python check.py parts`

---

## `regular.py`

The ordinary model. Every layer does two things: look around (attention), then think (MLP).

### 1. Config

- **Out:** the sizes
- **Cue:** **512, 8, 8, 4.** Width 512, 8 layers, 8 heads, 4 key/value heads. The MLP is 1408, or 2.75 x 512.

```python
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
```

### 2. Attention setup

- **In:** sizes
- **Out:** four linear layers
- **Cue:** **Q, K, V, out.** K and V are half as wide, because two heads share each one.

```python
class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        kv_dim = c.dim // c.heads * c.kv_heads
        self.q = linear(c.dim, c.dim)
        self.k = linear(c.dim, kv_dim)
        self.v = linear(c.dim, kv_dim)
        self.out = linear(c.dim, c.dim)
```

### 3. Attention forward

- **In:** x
- **Out:** x, mixed with earlier tokens
- **Cue:** **Split, spin, share, attend, join.** Spin Q and K only, never V.

```python
    def forward(self, x):
        c, pos = self.c, torch.arange(x.size(1), device=x.device)
        q = rope(split_heads(self.q(x), c.heads), pos)
        k = rope(split_heads(self.k(x), c.kv_heads), pos)
        v = split_heads(self.v(x), c.kv_heads)
        share = c.heads // c.kv_heads            # each k, v serves 2 heads
        k, v = k.repeat_interleave(share, 1), v.repeat_interleave(share, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).flatten(-2))
```

### 4. `Layer`

- **In:** x
- **Out:** x, improved twice
- **Cue:** **Norm, do, add. Twice.**

```python
class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.attn = nn.RMSNorm(c.dim), Attention(c)
        self.norm2, self.mlp = nn.RMSNorm(c.dim), SwiGLU(c.dim, c.hidden)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))
```

### 5. Full model

- **In:** token ids
- **Out:** guesses, or the loss
- **Cue:** **Embed, layers, norm, un-embed.** The last step reuses the embedding table.

```python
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
```

**Check:** `python check.py regular`

---

## `train.py`

The loop that teaches any model. If you memorize only one file, pick this one.

### 1. Settings and `get_batch`

- **In:** a split name
- **Out:** inputs and targets
- **Cue:** **Same text, shifted by one.** `x[:, :-1]` is the question and `x[:, 1:]` is the answer.

```python
import math, os, sys, time
import numpy as np
import torch
from models import build

name, seed = sys.argv[1], int(sys.argv[2])       # python train.py regular 0
STEPS, WARMUP, LR = 2000, 100, 3e-4
BATCH, ACCUM, CONTEXT = 16, 8, 512               # 65k tokens per step
run = f"{name}-{seed}"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(seed)

def get_batch(split, rng):
    data = np.memmap(split + ".bin", dtype=np.uint16, mode="r")
    starts = rng.integers(0, len(data) - CONTEXT - 1, BATCH)
    x = np.stack([data[i : i + CONTEXT + 1] for i in starts]).astype(np.int64)
    x = torch.from_numpy(x).to(device)
    return x[:, :-1], x[:, 1:]
```

### 2. `loss_on` and `lr_at`

- **In:** a step number
- **Out:** how fast to learn
- **Cue:** **Ramp up, then glide down.** A straight line up, then half a cosine wave down to 10%.

```python
def loss_on(split, rng):
    with torch.autocast(device, dtype=torch.bfloat16):
        return model(*get_batch(split, rng))

def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    t = (step - WARMUP) / (STEPS - WARMUP)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))
```

### 3. Model, optimizer, resume

- **In:** a model name
- **Out:** everything ready to run
- **Cue:** **Big weights decay, small ones don't.** Then pick up from the last save, if there is one.

```python
model = build(name).to(device)
big = [p for p in model.parameters() if p.dim() == 2]
small = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": big, "weight_decay": 0.1},
                         {"params": small, "weight_decay": 0.0}], betas=(0.9, 0.95))
print(run, f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

first = 0
if os.path.exists(run + ".pt"):                  # resume
    saved = torch.load(run + ".pt", map_location=device)
    model.load_state_dict(saved["model"])
    opt.load_state_dict(saved["opt"])
    first = saved["step"]
```

### 4. The training step

- **In:** a batch
- **Out:** a slightly better model
- **Cue:** **Rate, loss, backward, clip, step, zero.** Say it out loud: this is the heart of training.

```python
clock = time.time()
for step in range(first, STEPS):
    for group in opt.param_groups:
        group["lr"] = lr_at(step)
    rng = np.random.default_rng((seed, step))    # same batches for every model
    total = 0.0
    for _ in range(ACCUM):
        loss, extra = loss_on("train", rng)
        ((loss + extra) / ACCUM).backward()
        total += loss.item() / ACCUM
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad()
```

### 5. Validate and save

- **In:** the current model
- **Out:** a log line and a saved file
- **Cue:** **Eval, measure, train, log, save.** Switch to `eval` before measuring and back to `train` after.

```python
    if (step + 1) % 100 == 0:
        speed = (step + 1 - first) * BATCH * ACCUM * CONTEXT / (time.time() - clock)
        model.eval()
        rng = np.random.default_rng(0)           # same validation batches every time
        with torch.no_grad():
            val = sum(loss_on("val", rng)[0].item() for _ in range(40)) / 40
        model.train()
        print(f"{run} step {step + 1} train {total:.3f} val {val:.3f} speed {speed:.0f}")
        with open(run + ".csv", "a") as f:
            f.write(f"{step + 1},{total},{val},{speed}\n")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step + 1}, run + ".pt")
```

**Check:** `python check.py train`

---

## `data.py`

Turns web pages and code into one long row of numbers.

### 1. Download and clean

- **In:** dataset names
- **Out:** a shuffled list of texts
- **Cue:** **Stream, strip, hash, keep.** The hash spots copies. Drop anything under 200 characters.

```python
import hashlib, random
import numpy as np
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

SOURCES = [  # name, config, text column, number of docs
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 100_000),
    ("codeparrot/codeparrot-clean", None, "content", 10_000),
]

docs, seen = [], set()
for name, config, column, limit in SOURCES:
    stream = load_dataset(name, config, split="train", streaming=True)
    for row in stream.take(limit):
        text = row[column].strip()
        key = hashlib.md5(text.encode()).digest()
        if len(text) > 200 and key not in seen:  # skip junk and copies
            seen.add(key)
            docs.append(text)
random.Random(0).shuffle(docs)                   # mix web and code
```

### 2. Tokenizer

- **In:** texts
- **Out:** `tokenizer.json`
- **Cue:** **Train on some, use on all.** 20,000 texts are enough to learn 16,384 tokens.

```python
END = "<|endoftext|>"
tok = ByteLevelBPETokenizer()
tok.train_from_iterator(docs[:20_000], vocab_size=16_384, special_tokens=[END])
tok.save("tokenizer.json")
```

### 3. Save to file

- **In:** texts
- **Out:** `train.bin` and `val.bin`
- **Cue:** **1% to test, 99% to learn.** Every text ends with the END token.

```python
cut = len(docs) // 100                           # 1% for validation
for split, part in [("val", docs[:cut]), ("train", docs[cut:])]:
    with open(split + ".bin", "wb") as f:
        for text in part:
            ids = tok.encode(text).ids + [tok.token_to_id(END)]
            np.array(ids, dtype=np.uint16).tofile(f)
```

**Check:** `python check.py data`

---

## `moe.py`

Eight specialists, but each token visits only two, plus one that everybody visits.

### 1. Setup

- **In:** sizes
- **Out:** a router, a shared expert, 8 experts, a bias
- **Cue:** **One router, one shared, many experts, one bias.** The bias is a buffer because it isn't trained by gradients.

```python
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
```

### 2. Choose experts

- **In:** tokens
- **Out:** 2 experts and 2 weights per token
- **Cue:** **Score, choose, weigh.** The bias helps choose, but it never changes the weights.

```python
    def forward(self, x):
        flat = x.flatten(0, 1)                   # (tokens, dim)
        score = F.softplus(self.router(flat).float()).sqrt()
        chosen = (score + self.bias).topk(self.active).indices
        weight = score.gather(-1, chosen)
        weight = weight / weight.sum(-1, keepdim=True)
```

### 3. Run experts

- **In:** tokens and choices
- **Out:** the combined answer
- **Cue:** **Shared first, then each expert gets its own tokens.** `index_add` puts the answers back in place.

```python
        out = self.shared(flat)                  # every token uses this one
        for i, expert in enumerate(self.experts):
            token, slot = (chosen == i).nonzero(as_tuple=True)
            y = weight[token, slot, None] * expert(flat[token])
            out = out.index_add(0, token, y.type_as(out))

        if self.training:
            self.balance(chosen)
        return out.view_as(x)
```

### 4. `balance`

- **In:** the choices
- **Out:** a nudged bias
- **Cue:** **Busy goes down, idle goes up.** Average load minus your load, sign only, times 0.001.

```python
    @torch.no_grad()
    def balance(self, chosen):                   # help experts with too little work
        load = torch.bincount(chosen.flatten(), minlength=len(self.bias)).float()
        self.bias += 0.001 * torch.sign(load.mean() - load)
```

**Check:** `python check.py moe`

---

## `mhc.py`

Four copies of the residual stream, mixed safely.

### 1. `blend` and `sinkhorn`

- **In:** four streams; a positive matrix
- **Out:** one stream; a balanced matrix
- **Cue:** **Columns, rows, repeat 20 times.** Divide by the sums until every row and column adds up to 1.

```python
import torch
import torch.nn as nn

# X_next = B X + C f(A X), where X holds n residual streams

def blend(A, X):                                 # n streams -> 1
    return (A[..., None] * X).sum(-2)

def sinkhorn(m):                                 # make rows and columns sum to 1
    for _ in range(20):
        m = m / m.sum(-2, keepdim=True)
        m = m / m.sum(-1, keepdim=True)
    return m
```

### 2. Setup

- **In:** sizes
- **Out:** one linear layer that makes A, C, and B
- **Cue:** **n + n + n x n.** The bias starts B near the identity, so it begins like a plain residual.

```python
class HyperConnection(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = self.n = c.streams
        self.norm = nn.RMSNorm(n * c.dim)
        self.mix = nn.Linear(n * c.dim, n + n + n * n)

    def start_simple(self):                      # B starts close to the identity
        n = self.n
        nn.init.normal_(self.mix.weight, std=0.002)
        start = torch.cat((torch.zeros(2 * n), 4 * torch.eye(n).flatten()))
        with torch.no_grad():
            self.mix.bias.copy_(start)
```

### 3. Forward

- **In:** X, the old A, and f
- **Out:** the new X and the next A
- **Cue:** **X = B X + C f(A X).** Use the A you were given, and return the A you just made.

```python
    def forward(self, X, A, f):                  # A comes from the previous step
        n = self.n
        mix = self.mix(self.norm(X.flatten(-2))).float()
        a, c, b = mix.split((n, n, n * n), dim=-1)
        B = sinkhorn(b.unflatten(-1, (n, n)).exp())
        C = 2 * c.sigmoid()
        y = f(blend(A, X))
        X = B.type_as(X) @ X + C[..., None] * y[..., None, :]
        return X, a.sigmoid()                    # this A is for the next step
```

**Check:** `python check.py mhc`

---

## `csa2.py`

Reads recent tokens, plus a few picks from a shared memory. The hardest file: take your time.

### 1. `half_rope`

- **In:** vectors and positions
- **Out:** vectors with the second half rotated
- **Cue:** **Cut in half, spin the second, glue.**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from parts import linear, rope, split_heads

def half_rope(x, pos, sign=1):                   # rotate only the second half
    a, b = x.chunk(2, -1)
    return torch.cat((a, rope(b, pos, sign)), -1)
```

### 2. `Memory`

- **In:** hidden states
- **Out:** entries and their keys
- **Cue:** **Group, weigh, sum, norm.** Softmax runs inside each group. The key is made from a detached entry.

```python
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
```

### 3. `Picker`

- **In:** queries and keys
- **Out:** scores and a yes/no mask
- **Cue:** **Match, weigh, hide, pick.** Hide entries whose group isn't finished: `(pos + 1) // ratio`.

```python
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
```

### 4. `picker_loss`

- **In:** scores and the real attention
- **Out:** one number
- **Cue:** **Copy the teacher.** The real attention is the teacher. Compare them only on the picked entries.

```python
def picker_loss(score, pick, target):            # copy what real attention liked
    target = target * pick
    target = target / target.sum(-1, keepdim=True).clamp(min=1e-9)
    guess = score.masked_fill(~pick, -1e9).log_softmax(-1)
    return (target * ((target + 1e-9).log() - guess)).sum(-1).mean()
```

### 5. `CSA2` setup

- **In:** sizes, mode, ratio
- **Out:** the layers this mode needs
- **Cue:** **Down, up, one KV, a sink.** `full` gets a Memory. `full` and `reindex` get a Picker.

```python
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
```

### 6. `CSA2` forward

- **In:** x, the source, and the shared dict
- **Out:** x, mixed with near and far tokens
- **Cue:** **Near, far, attend.** Learn it as three small parts.

#### Part A: near

**Query, then window.** Age must be 0 or more, and less than the window.

```python
    def forward(self, x, source, shared):
        c, (B, T, _) = self.c, x.shape
        pos = torch.arange(T, device=x.device)
        query = self.norm(self.down(x))
        q = half_rope(split_heads(self.q(query), c.heads), pos)

        # 1. recent tokens (one vector is both key and value)
        kv = half_rope(self.kv_norm(self.kv(x)), pos)
        age = pos[:, None] - pos
        see = ((age >= 0) & (age < c.window)).expand(B, T, T)
```

#### Part B: far

**Build? Pick? Then join.** Join memory to the window on the entry axis.

```python
        # 2. shared memory
        if self.mode == "full":
            shared["entry"], shared["key"] = self.memory(source)
        if self.picks:
            score, shared["pick"] = self.picker(
                x.detach(), query.detach(), shared["key"], self.ratio)
        if self.mode != "window":
            kv = torch.cat((kv, shared["entry"]), 1)
            see = torch.cat((see, shared["pick"]), -1)
```

#### Part C: attend

**Score, hide, sink, softmax, spin back.** Drop the sink column with `[..., 1:]`.

```python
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
```

**Check:** `python check.py csa2`

---

## `dsv41.py`

Joins the three special parts into one model.

### 1. Config

- **Out:** the sizes
- **Cue:** **Encoder: window, full, reuse, reuse. Decoder: full, reuse, reindex, reuse.**

```python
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
```

### 2. `Layer`

- **In:** X, A, source, shared
- **Out:** new X and A
- **Cue:** **Wrap attention, wrap MoE.** Each one gets its own hyper-connection.

```python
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
```

### 3. Model setup

- **In:** config
- **Out:** all the layers
- **Cue:** **Encoder ratio 2, decoder ratio 1.** Set all weights first, then call `start_simple`.

```python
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
```

### 4. Model forward

- **In:** token ids
- **Out:** guesses, or the loss
- **Cue:** **Copy, encode, blend, decode, blend.** Make 4 streams, and read stream 0 first.

```python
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
```

**Check:** `python check.py dsv41`

---

## Just copy these

They are simple helpers, so don't spend time memorizing them.

```bash
cp answers/models.py answers/compare.py answers/generate.py mine/
```

- `models.py`: Names the three models.
- `compare.py`: Prints the final table.
- `generate.py`: Writes text with a trained model.

---

## All cues on one page

Cover the right column and test yourself.

| Chunk | Cue |
|---|---|
| `parts` 1. `linear` and `split_heads` | No bias. Cut, then swap. |
| `parts` 2. `rope` | Speed, angle, spin. |
| `parts` 3. `SwiGLU` | Gate times up, then down. |
| `parts` 4. `init_weights` and the loss | Matrices get 0.02. Flatten, then compare. |
| `regular` 1. Config | 512, 8, 8, 4. |
| `regular` 2. Attention setup | Q, K, V, out. |
| `regular` 3. Attention forward | Split, spin, share, attend, join. |
| `regular` 4. `Layer` | Norm, do, add. Twice. |
| `regular` 5. Full model | Embed, layers, norm, un-embed. |
| `train` 1. Settings and `get_batch` | Same text, shifted by one. |
| `train` 2. `loss_on` and `lr_at` | Ramp up, then glide down. |
| `train` 3. Model, optimizer, resume | Big weights decay, small ones don't. |
| `train` 4. The training step | Rate, loss, backward, clip, step, zero. |
| `train` 5. Validate and save | Eval, measure, train, log, save. |
| `data` 1. Download and clean | Stream, strip, hash, keep. |
| `data` 2. Tokenizer | Train on some, use on all. |
| `data` 3. Save to file | 1% to test, 99% to learn. |
| `moe` 1. Setup | One router, one shared, many experts, one bias. |
| `moe` 2. Choose experts | Score, choose, weigh. |
| `moe` 3. Run experts | Shared first, then each expert gets its own tokens. |
| `moe` 4. `balance` | Busy goes down, idle goes up. |
| `mhc` 1. `blend` and `sinkhorn` | Columns, rows, repeat 20 times. |
| `mhc` 2. Setup | n + n + n x n. |
| `mhc` 3. Forward | X = B X + C f(A X). |
| `csa2` 1. `half_rope` | Cut in half, spin the second, glue. |
| `csa2` 2. `Memory` | Group, weigh, sum, norm. |
| `csa2` 3. `Picker` | Match, weigh, hide, pick. |
| `csa2` 4. `picker_loss` | Copy the teacher. |
| `csa2` 5. `CSA2` setup | Down, up, one KV, a sink. |
| `csa2` 6. `CSA2` forward | Near, far, attend. |
| `dsv41` 1. Config | Encoder: window, full, reuse, reuse. Decoder: full, reuse, reindex, reuse. |
| `dsv41` 2. `Layer` | Wrap attention, wrap MoE. |
| `dsv41` 3. Model setup | Encoder ratio 2, decoder ratio 1. |
| `dsv41` 4. Model forward | Copy, encode, blend, decode, blend. |
