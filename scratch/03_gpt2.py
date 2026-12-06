"""
03 - GPT-2 from scratch (decoder-only Transformer), char-level, trained on a tiny corpus.

Same architecture as GPT-2; only the size differs.
GPT-2 small (124M) = n_layer 12, n_head 12, n_embd 768, block_size 1024, vocab 50257 (BPE).

Interview hooks (each is marked with  # Q:  in the code):
  * causal mask, why scale by 1/sqrt(d_head)
  * pre-LayerNorm vs post-LN
  * weight tying (token embedding == output head)
  * residual-projection init scaled by 1/sqrt(2 * n_layer)
  * weight decay only on 2-D (matmul) params
  * LR warmup + cosine decay, grad clipping
  * sampling: temperature, top-k

Shape notation used throughout the comments:
  B = batch size          (how many independent sequences are processed at once)
  T = sequence length     (number of tokens in each sequence, T <= block_size)
  C = n_embd              (width of the vector that represents each token)
  h = n_head              (number of attention heads)
  d_head = C // h         (width of each head)
  V = vocab_size          (number of distinct tokens)
"""
import math                                  # sqrt / cos / log for scaling, LR schedule, sanity check
import time                                  # wall-clock timing of the training loop
from contextlib import nullcontext           # a "do nothing" context manager (used when not on GPU)
from dataclasses import dataclass            # concise config class with defaults

import torch
import torch.nn as nn                        # layers: Linear, Embedding, LayerNorm, Dropout, ...
import torch.nn.functional as F              # stateless ops: softmax, gelu, cross_entropy, ...

# Fix the random seed so weight init, batch sampling and text generation are reproducible.
torch.manual_seed(0)

# Use the GPU if one is available, otherwise fall back to the CPU.
device = "cuda" if torch.cuda.is_available() else "cpu"

# Q: mixed precision. bf16 autocast on GPU (no loss scaling needed, unlike fp16).
# Inside a `with amp:` block, matmuls run in bfloat16 (faster, half the memory) while
# numerically sensitive ops (softmax, losses, reductions) stay in float32. bf16 has the same
# exponent range as fp32, so gradients don't underflow and no GradScaler is needed.
# On CPU we just use nullcontext(), i.e. plain float32.
amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()

# ---------------------------------------------------------------- 1. Data (char-level tokenizer)
# A tiny training corpus, repeated 20 times so there is enough text to sample batches from.
# The model will mostly memorise it -- that's fine, the point is to watch the loss go down
# and see the model produce sensible-looking text.
text = """
A neural network learns by adjusting its weights to reduce a loss.
The gradient tells each weight which way to move, and the learning rate tells it how far.
Attention lets every token look back at the tokens before it and decide what matters.
A transformer stacks attention and small feed-forward layers, joined by residual paths.
Training is simple to write and hard to get right: check the data, check the loss,
check the gradients, and always look at what the model actually generates.
""" * 20

# Character-level tokenizer: every unique character is one token.
# (GPT-2 uses a BPE tokenizer with 50257 sub-word tokens instead; the model doesn't care.)
chars = sorted(set(text))                      # the vocabulary: sorted list of unique characters
stoi = {c: i for i, c in enumerate(chars)}     # "string to integer": char -> token id
itos = {i: c for c, i in stoi.items()}         # "integer to string": token id -> char
encode = lambda s: [stoi[c] for c in s]        # "hello" -> [ids...]
decode = lambda ids: "".join(itos[i] for i in ids)  # [ids...] -> "hello"

# Encode the whole corpus into one long 1-D tensor of token ids.
data = torch.tensor(encode(text), dtype=torch.long)

# First 90% of the tokens for training, last 10% for validation.
# (A contiguous split, not a random one, so validation text is not interleaved with training text.)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split, block_size, batch_size):
    """Sample `batch_size` random windows of length `block_size` from the chosen split.

    Returns
      x: (B, T) input token ids
      y: (B, T) target token ids, where y[b, t] is the token that comes right after x[b, t]
    """
    d = train_data if split == "train" else val_data
    # Random start positions; the "- block_size - 1" keeps the y window (shifted by 1) in range.
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    # Slice out each window and stack them into a (B, T) matrix.
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])   # targets = inputs shifted by 1
    # Note: one window gives T training examples at once -- predict token t+1 from tokens 0..t,
    # for every t. The causal mask in attention is what makes this valid.
    return x.to(device), y.to(device)


# ---------------------------------------------------------------- 2. Model
@dataclass
class GPTConfig:
    """Hyper-parameters of the model. Defaults are GPT-2 small (124M params)."""
    vocab_size: int = 50257   # number of distinct tokens (rows of the embedding table)
    block_size: int = 1024    # maximum context length (number of positions the model can see)
    n_layer: int = 12         # number of Transformer blocks stacked on top of each other
    n_head: int = 12          # number of attention heads per block
    n_embd: int = 768         # width of the residual stream (size of each token's vector)
    dropout: float = 0.0      # dropout probability (GPT-2 pre-training used little/none)
    bias: bool = True         # whether Linear layers have a bias term (GPT-2 does)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where each token can only look at itself and earlier tokens.

    This is the "communication" step: it lets information flow *between* positions.
    """

    def __init__(self, cfg):
        super().__init__()
        # Each head gets an equal slice of the embedding, so C must divide evenly by n_head.
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head, self.n_embd = cfg.n_head, cfg.n_embd

        # One Linear layer that produces queries, keys and values together (C -> 3C).
        # Equivalent to three separate C -> C layers, but one bigger matmul is faster.
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)  # fused q, k, v

        # Output projection: mixes the concatenated head outputs back into the residual stream.
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        # Tag this layer so GPT._init_weights gives it a smaller init (it writes into the residual).
        self.c_proj.RESIDUAL_SCALE = True

        self.attn_drop = nn.Dropout(cfg.dropout)   # dropout on the attention probabilities
        self.resid_drop = nn.Dropout(cfg.dropout)  # dropout on the output before it joins the residual

        # lower-triangular mask: position t may only attend to positions <= t
        #   e.g. block_size=4 ->  [[1,0,0,0],
        #                          [1,1,0,0],
        #                          [1,1,1,0],
        #                          [1,1,1,1]]
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        # register_buffer: moves with .to(device) but is not a trainable parameter.
        # Shape (1, 1, T, T) so it broadcasts over batch and heads.
        # persistent=False: don't save it in the state_dict (it can always be rebuilt).
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x, use_sdpa=False):
        B, T, C = x.shape

        # Project every token to q, k, v, then split the 3C output into three (B, T, C) tensors.
        #   q (query): "what am I looking for?"
        #   k (key):   "what do I contain?"
        #   v (value): "what do I pass on if someone attends to me?"
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Split C into n_head heads of size d_head and move the head dimension next to batch,
        # so every head runs attention independently (and in parallel).
        # (B, T, C) -> (B, n_head, T, d_head)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))

        if use_sdpa:  # fused / FlashAttention kernel in practice
            # PyTorch's built-in attention: same math as the manual branch below, but it never
            # materialises the full (T, T) matrix, so it is faster and uses far less memory.
            # is_causal=True applies the same lower-triangular mask internally.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=self.attn_drop.p if self.training else 0.0)
        else:         # explicit version — what interviewers usually ask you to write
            # Attention scores: dot product of every query with every key -> (B, h, T, T).
            # att[b, h, i, j] = how much token i (query) "matches" token j (key).
            # Q: scale by 1/sqrt(d_head) so dot products don't grow with dim and saturate softmax
            #    (if q, k have unit-variance entries, q·k has variance d_head; dividing by
            #     sqrt(d_head) brings it back to ~1, so softmax isn't pushed to one-hot and
            #     gradients don't vanish).
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))       # (B, h, T, T)

            # Causal mask: set scores for future positions (j > i) to -inf, so after softmax
            # they become exactly 0. Slice [:T, :T] because T can be shorter than block_size.
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))

            # Softmax over the key dimension turns each row into weights that sum to 1,
            # then (optionally) drop some of those weights during training.
            att = self.attn_drop(F.softmax(att, dim=-1))

            # Weighted sum of value vectors: each token gets a mix of the earlier tokens' values.
            y = att @ v                                                   # (B, h, T, d_head)

        # Undo the head split: (B, h, T, d_head) -> (B, T, h, d_head) -> (B, T, C).
        # .contiguous() is needed because transpose makes the memory layout non-contiguous,
        # and .view() requires contiguous memory.
        y = y.transpose(1, 2).contiguous().view(B, T, C)                  # re-merge heads

        # Mix information across heads with the output projection, then dropout.
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network.

    This is the "computation" step: it processes each token independently
    (no information moves between positions here).
    """

    def __init__(self, cfg):
        super().__init__()
        # Expand to 4x the width, apply a non-linearity, then project back down.
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)   # 4x expansion
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        # Also writes into the residual stream -> smaller init (see GPT._init_weights).
        self.c_proj.RESIDUAL_SCALE = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # (B, T, C) -> (B, T, 4C) -> GELU -> (B, T, C) -> dropout
        # GELU is a smooth version of ReLU; GPT-2 used the cheaper tanh approximation of it,
        # so approximate="tanh" reproduces the original model exactly.
        return self.drop(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))  # GPT-2 used tanh-GELU


class Block(nn.Module):
    """One Transformer block: attention (communicate) followed by MLP (compute),
    each wrapped in a residual connection with LayerNorm applied *before* the sublayer."""

    # Q: pre-LN (LN before each sublayer) keeps a clean residual stream -> more stable deep training
    #    Post-LN (original 2017 Transformer) is  x = LN(x + f(x)): the normalisation sits on the
    #    residual path, so gradients must pass through every LN, which makes deep models hard to
    #    train without careful warmup. Pre-LN is  x = x + f(LN(x)): the identity path is untouched,
    #    so gradients flow straight from the loss to early layers.
    def __init__(self, cfg):
        super().__init__()
        self.ln_1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln_2, self.mlp = nn.LayerNorm(cfg.n_embd), MLP(cfg)

    def forward(self, x):
        # "x = x + ..." is the residual connection: each sublayer only *adds* an update
        # to the running representation instead of replacing it.
        x = x + self.attn(self.ln_1(x))   # communicate across tokens
        x = x + self.mlp(self.ln_2(x))    # compute per token
        return x


class GPT(nn.Module):
    """The full model: embeddings -> n_layer Blocks -> final LayerNorm -> linear head to vocab logits."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Names (wte, wpe, h, ln_f, ...) match the official GPT-2 checkpoint, so pretrained
        # HuggingFace weights could be loaded into this model by name.
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),   # token embeddings
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),   # learned absolute positions
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd),                  # final LN (needed with pre-LN)
            # (with pre-LN, the output of the last block was never normalised, so we add one LN here)
        ))
        # Language-model head: maps each final C-dim vector to V scores ("logits"), one per token.
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Q: weight tying — saves vocab*n_embd params (~38M in GPT-2 small) and helps generalization
        #    The input embedding (token -> vector) and the output head (vector -> token scores) share
        #    one matrix of shape (V, C). Intuition: tokens that are similar going in should be
        #    scored similarly coming out. Both now point to the *same* tensor, so gradients from
        #    both uses accumulate into it.
        self.lm_head.weight = self.transformer.wte.weight

        # Recursively call _init_weights on every sub-module to set GPT-2-style initial weights.
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02   # GPT-2's default init standard deviation
            # Q: each block adds 2 residual contributions; scale so the stream's variance doesn't grow with depth
            #    The residual stream is a sum of 2*n_layer updates (attn + mlp per block). If each
            #    has variance s^2, the sum has variance 2*n_layer*s^2. Shrinking std by
            #    1/sqrt(2*n_layer) keeps the total variance roughly constant regardless of depth.
            if getattr(m, "RESIDUAL_SCALE", False):
                std *= (2 * self.cfg.n_layer) ** -0.5
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)        # biases start at zero
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
        # LayerNorm keeps PyTorch's default init (weight=1, bias=0), i.e. starts as plain normalisation.

    def forward(self, idx, targets=None):
        """idx: (B, T) token ids. targets: optional (B, T) next-token ids.
        Returns logits (B, T, V) and the mean cross-entropy loss (or None)."""
        B, T = idx.shape
        # Positional embeddings only exist for block_size positions.
        assert T <= self.cfg.block_size

        # Position indices 0, 1, ..., T-1.
        pos = torch.arange(T, device=idx.device)

        # Token embedding (B, T, C) + position embedding (T, C) -> broadcast-added to (B, T, C).
        # Without position info, attention is permutation-invariant and couldn't tell word order.
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        # Pass through every Transformer block in order.
        for block in self.transformer.h:
            x = block(x)

        # Final LayerNorm, then project to vocabulary logits.
        logits = self.lm_head(self.transformer.ln_f(x))    # (B, T, vocab)

        loss = None
        if targets is not None:
            # cross_entropy expects (N, V) logits and (N,) class ids, so flatten B and T together:
            # every position in every sequence is one classification example ("which token is next?").
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizer(self, lr, weight_decay):
        # Q: decay matmul weights / embeddings (dim >= 2); never biases or LayerNorm gains
        #    Weight decay pulls weights toward 0 as regularisation. That makes sense for big
        #    weight matrices, but biases and LayerNorm scales are 1-D, few in number, and
        #    shrinking them only hurts (e.g. pushing a LayerNorm gain toward 0 kills the signal).
        params = [p for p in self.parameters() if p.requires_grad]
        # (self.parameters() de-duplicates, so the tied wte/lm_head matrix appears only once.)
        decay = [p for p in params if p.dim() >= 2]      # Linear weights, embeddings
        no_decay = [p for p in params if p.dim() < 2]    # biases, LayerNorm weight/bias
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        # AdamW = Adam with *decoupled* weight decay (applied directly to weights, not via the gradient).
        # betas=(0.9, 0.95): beta2 lower than the 0.999 default makes the second-moment estimate
        # react faster, which is more stable for large Transformers (GPT-3 setting).
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    @torch.no_grad()   # no gradients needed when sampling -> saves memory and time
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive sampling: repeatedly predict the next token and append it.

        idx: (B, T) starting token ids (the prompt). Returns (B, T + max_new_tokens).
        """
        for _ in range(max_new_tokens):
            # The model can only see block_size tokens, so keep just the most recent ones.
            idx_cond = idx[:, -self.cfg.block_size:]          # crop to context window

            # Forward pass gives logits for every position, shape (B, T, V).
            logits, _ = self(idx_cond)

            # We only need the prediction for the next token, i.e. from the last position -> (B, V).
            # Temperature: <1 sharpens the distribution (safer, more repetitive),
            #              >1 flattens it (more random / creative), 1 = unchanged.
            logits = logits[:, -1, :] / temperature           # only the last position

            if top_k is not None:
                # Top-k: keep only the k most likely tokens; everything else gets -inf (prob 0).
                # v holds the top-k values in descending order, so v[:, [-1]] is the k-th largest
                # (kept as shape (B, 1) so it broadcasts against (B, V)).
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            # Convert logits to probabilities and sample one token id per sequence -> (B, 1).
            # (Using argmax instead would be greedy decoding, which tends to loop/repeat.)
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            # Append the new token and repeat.
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# ---------------------------------------------------------------- 3. Train
# A tiny GPT: same architecture as GPT-2, just much smaller so it trains in minutes on a CPU.
cfg = GPTConfig(vocab_size=len(chars), block_size=64, n_layer=4, n_head=4, n_embd=128, dropout=0.1)
model = GPT(cfg).to(device)
print(f"vocab {cfg.vocab_size} | params {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# Sanity check before training: loss at init should be about ln(vocab_size)
# With small random weights the model predicts a roughly uniform distribution over V tokens,
# so cross-entropy = -ln(1/V) = ln(V). A much larger value means a bad init (overconfident logits).
xb, yb = get_batch("train", cfg.block_size, 32)
print(f"init loss {model(xb, yb)[1].item():.3f}  (expected ~ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.3f})")

# Training hyper-parameters: total steps, warmup steps, batch size, peak learning rate.
MAX_STEPS, WARMUP, BATCH, LR = 1500, 100, 32, 1e-3
optimizer = model.configure_optimizer(lr=LR, weight_decay=0.1)


def lr_lambda(step):  # Q: linear warmup, then cosine decay to 10% of peak
    """Returns a multiplier on the base LR for a given step.

    Warmup: early on, Adam's moment estimates are noisy and the weights are random, so big steps
    can blow training up; ramping LR from ~0 to peak avoids that.
    Cosine decay: smoothly lowers LR so the model can settle into a good minimum at the end.
    """
    if step < WARMUP:
        return (step + 1) / WARMUP                       # 1/WARMUP, 2/WARMUP, ..., 1.0
    progress = (step - WARMUP) / max(1, MAX_STEPS - WARMUP)   # goes 0 -> 1 after warmup
    # 0.5 * (1 + cos(pi * progress)) goes 1 -> 0; rescale so the multiplier goes 1.0 -> 0.1.
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


# LambdaLR sets lr = LR * lr_lambda(step) each time scheduler.step() is called.
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.inference_mode()   # like no_grad, but even cheaper; fine since we never backprop here
def estimate_loss(iters=20):
    """Average loss over `iters` random batches for both splits.
    A single batch's loss is noisy; averaging gives a more reliable number to print."""
    model.eval()          # turn dropout off for evaluation
    out = {}
    for split in ("train", "val"):
        # model(x, y) returns (logits, loss); [1] picks the loss.
        losses = [model(*get_batch(split, cfg.block_size, BATCH))[1].item() for _ in range(iters)]
        out[split] = sum(losses) / len(losses)
    model.train()         # back to training mode (dropout on)
    return out


model.train()
t0 = time.time()
# Loop to MAX_STEPS inclusive so we also get an evaluation printout after the final step.
for step in range(MAX_STEPS + 1):
    # Every 250 steps, report train/val loss and the current learning rate.
    # If val loss starts rising while train keeps falling, the model is overfitting.
    if step % 250 == 0:
        L = estimate_loss()
        print(f"step {step:5d} | train {L['train']:.4f} | val {L['val']:.4f} | "
              f"lr {scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s")
    if step == MAX_STEPS:
        break

    # 1) Get a fresh random batch.
    xb, yb = get_batch("train", cfg.block_size, BATCH)

    # 2) Forward pass (in bf16 on GPU via autocast).
    with amp:
        _, loss = model(xb, yb)

    # 3) Clear old gradients. set_to_none=True frees the memory instead of filling it with zeros.
    optimizer.zero_grad(set_to_none=True)

    # 4) Backward pass: compute d(loss)/d(param) for every parameter.
    loss.backward()

    # 5) Gradient clipping: if the total gradient norm exceeds 1.0, scale all gradients down
    #    so it equals 1.0. Direction is preserved; only the step size is capped.
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # Q: guards against loss spikes

    # 6) Update the weights, then advance the learning-rate schedule by one step.
    optimizer.step()
    scheduler.step()

# ---------------------------------------------------------------- 4. Check SDPA == manual attention, then sample
model.eval()   # disable dropout so both attention paths are deterministic and comparable
with torch.inference_mode():
    # Random input of shape (B=2, T=16, C) fed to the first block's attention layer.
    x = torch.randn(2, 16, cfg.n_embd, device=device)
    attn = model.transformer.h[0].attn
    # The manual implementation and PyTorch's fused kernel should agree up to float rounding
    # (expect something tiny like 1e-7 on CPU). A large difference means a bug in the manual version.
    print(f"\nmanual vs SDPA max diff: {(attn(x) - attn(x, use_sdpa=True)).abs().max().item():.2e}")

# Encode a prompt, wrap it in a list to add the batch dimension -> shape (1, T).
prompt = torch.tensor([encode("Attention")], device=device)
print("\n--- sample ---")
# Generate 200 new characters (temperature 0.8 = slightly conservative, top-k 10),
# take the first (only) sequence in the batch, and turn the ids back into text.
print(decode(model.generate(prompt, 200, temperature=0.8, top_k=10)[0].tolist()))
