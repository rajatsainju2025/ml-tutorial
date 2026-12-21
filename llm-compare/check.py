"""You don't need to type this file. Type into mine/, then run: python check.py moe

It compares mine/moe.py with answers/moe.py. Spacing and comments don't matter.
If the code differs, it tests whether both give the same numbers and gradients.
Files you haven't typed yet are borrowed from answers/, so any order works.
"""
import ast, difflib, importlib, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1].removesuffix(".py")

class C:                                         # tiny settings
    vocab, dim, hidden, experts, active, streams = 256, 32, 48, 4, 2, 4
    heads, head_dim, query_dim, window, top_k, pick_heads, pick_dim = 4, 16, 16, 6, 3, 2, 8
    layers, kv_heads = 2, 2
    encoder, decoder = ("window", "full", "reuse"), ("full", "reindex", "reuse")

def load(folders):
    """Import the file called `name`, looking in these folders first."""
    for m in ("parts", "regular", "moe", "mhc", "csa2", "dsv41"):
        sys.modules.pop(m, None)
    sys.path[:0] = [os.path.join(HERE, f) for f in folders]
    module = importlib.import_module(name)
    del sys.path[: len(folders)]
    return module

class Four(torch.nn.Module):                     # all memory modes of CSA2 together
    def __init__(self, M):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            M.CSA2(C, mode, 2) for mode in ("window", "full", "reuse", "reindex"))

    def forward(self, x):
        shared = {"loss": 0.0}
        for layer in self.layers:
            x = x + layer(x, x, shared)
        return x, shared["loss"]

def hyper(M):
    h = M.HyperConnection(C)
    h.start_simple()
    return h

def numbers(seed, *shape):
    return torch.from_numpy(np.random.default_rng(seed).normal(size=shape).astype(np.float32))

x = numbers(0, 2, 13, C.dim)
ids = torch.from_numpy(np.random.default_rng(1).integers(0, C.vocab, (2, 14)))
X, A = numbers(2, 2, 13, 4, C.dim), numbers(3, 2, 13, 4)
TESTS = {                                        # how to build it, how to run it
    "regular": (lambda M: M.Regular(C), lambda m: m(ids[:, :-1], ids[:, 1:])),
    "moe": (lambda M: M.MoE(C), lambda m: [m(x), m(x)]),
    "mhc": (hyper, lambda m: m(X, A, lambda z: z * 2)),
    "csa2": (Four, lambda m: m(x)),
    "dsv41": (lambda M: M.DSV41(C), lambda m: m(ids[:, :-1], ids[:, 1:])),
}

def close(a, b):
    return a.shape == b.shape and torch.allclose(a, b, atol=1e-5)

def same_parts(M, R):
    pos, z = torch.arange(13), numbers(4, 2, 13, 8)
    torch.manual_seed(0); a = M.SwiGLU(8, 16)
    torch.manual_seed(0); b = R.SwiGLU(8, 16)
    a.load_state_dict(b.state_dict())
    pairs = [(M.rope(z, pos), R.rope(z, pos)), (M.rope(z, pos, -1), R.rope(z, pos, -1)),
             (M.split_heads(z, 2), R.split_heads(z, 2)), (a(z), b(z)),
             (M.next_token_loss(z, ids[:, 1:] % 8), R.next_token_loss(z, ids[:, 1:] % 8))]
    M.init_weights(a)
    assert 0.01 < (a.up.weight ** 2).mean().item() ** 0.5 < 0.03, "init_weights: use std=0.02"
    assert M.linear(4, 4).bias is None, "linear should have bias=False"
    for i, (p, q) in enumerate(pairs):
        assert close(p, q), ["rope", "rope with sign=-1", "split_heads", "SwiGLU",
                             "next_token_loss"][i] + " gives a different result"

def same_model(M, R):
    make, run = TESTS[name]
    a, b = make(M), make(R)
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    assert pa.keys() == pb.keys(), f"different weight names: {sorted(pa.keys() ^ pb.keys())[:4]}"
    for n in pb:
        assert pa[n].shape == pb[n].shape, f"{n} has the wrong shape"
        if pb[n].dim() < 2:
            assert close(pa[n], pb[n]), f"{n} has a different starting value"
        else:
            ratio = ((pa[n] ** 2).mean() / (pb[n] ** 2).mean()).item()
            assert 0.3 < ratio < 3 or name in ("moe", "csa2"), f"{n} starts at a different scale"
    if name == "moe":
        b.bias.copy_(numbers(5, C.experts))      # so that forgetting the bias shows up
    a.load_state_dict(b.state_dict())
    out_a, out_b = run(a), run(b)
    for i, (p, q) in enumerate(zip(out_a, out_b)):
        if isinstance(q, torch.Tensor):
            assert close(p, q), f"output {i + 1} is different"
    for out in (out_a, out_b):
        tensors = [o for o in out if isinstance(o, torch.Tensor)]
        sum((o * o).sum() if o.dim() else o * 1e6 for o in tensors).backward()
    for n in pb:
        ga, gb = pa[n].grad, pb[n].grad
        assert (ga is None) == (gb is None), f"{n}: gradient missing or unexpected (check .detach())"
        if gb is not None:
            size = (gb ** 2).sum().item() ** 0.5
            gap = ((ga - gb) ** 2).sum().item() ** 0.5
            assert gap <= 1e-3 * size + 1e-5, f"{n}: wrong gradient (check .detach())"
    sa, sb = a.state_dict(), b.state_dict()
    for n in sb:
        if n.endswith("bias"):
            assert np.allclose(np.asarray(sa[n]), np.asarray(sb[n])), f"{n} was updated differently"

def clean(folder):
    tree = ast.parse(open(os.path.join(HERE, folder, name + ".py")).read())
    return ast.unparse(tree).splitlines()        # drops comments and spacing

def show_difference():
    lines = [l for l in difflib.unified_diff(clean("mine"), clean("answers"), n=0, lineterm="")
             if l[0] in "+-" and l[:3] not in ("+++", "---")]
    for l in lines[:8]:
        print(("  yours:    " if l[0] == "-" else "  original: ") + l[1:].strip())

try:
    if clean("mine") == clean("answers"):
        print(f"{name}: perfect, same as the original!")
        sys.exit()
except SyntaxError as e:
    sys.exit(f"{name}: Python can't read line {e.lineno}: {e.msg}")

if name not in TESTS and name != "parts":
    print(f"{name}: differs from the original. This file has no number test, so compare:")
    show_difference()
    sys.exit(1)
try:
    mine, original = load(["mine", "answers"]), load(["answers"])
    same_parts(mine, original) if name == "parts" else same_model(mine, original)
    print(f"{name}: written differently, but gives the same numbers in every test. Good!")
except Exception as e:
    print(f"{name}: not right yet. {type(e).__name__}: {e}")
    show_difference()
    sys.exit(1)
