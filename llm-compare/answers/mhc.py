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

    def forward(self, X, A, f):                  # A comes from the previous step
        n = self.n
        mix = self.mix(self.norm(X.flatten(-2))).float()
        a, c, b = mix.split((n, n, n * n), dim=-1)
        B = sinkhorn(b.unflatten(-1, (n, n)).exp())
        C = 2 * c.sigmoid()
        y = f(blend(A, X))
        X = B.type_as(X) @ X + C[..., None] * y[..., None, :]
        return X, a.sigmoid()                    # this A is for the next step
