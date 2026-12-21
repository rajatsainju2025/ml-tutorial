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

def loss_on(split, rng):
    with torch.autocast(device, dtype=torch.bfloat16):
        return model(*get_batch(split, rng))

def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    t = (step - WARMUP) / (STEPS - WARMUP)
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))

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
