"""
Hipercubo: a neuron in which the class is the face the energy drains through.

The neuron is a hypercube of cells in d dimensions (side n, n^d cells). Each
cell splits the energy it receives among its 2d neighbours according to
softmax(logits), the only parameters of the hypercube (plus a tiny even leak,
so that no closed loop can hold energy forever). Energy that crosses the
border leaves through one of the 2d faces. The fraction that leaves through
each face is the answer. There is no layer after it: face = class.

Input. Each piece of the input (an integer id: a hashed n-gram, a token,
anything) picks a row of a table. The row says where the piece deposits
energy in the hypercube: a center (d numbers), a width and a dose. The piece
becomes a gaussian blob of energy, and the input is the sum of the blobs.

Training. Everything is differentiable: the table learns where each piece
lands, and the cells learn where to send the energy that lands on them.

    python3 hipercubo.py        # checks that all the energy leaves, even from a closed loop

Same neuron as https://github.com/hipercubo-ai/hipercubo
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def step(e, p, d):
    """One routing step.

    e: energy (B, n, …, n). p: (1, 2d, n, …, n), fraction sent in each direction
    (+axis0, −axis0, +axis1, …). Returns the energy that stayed inside and the
    energy that left through each face (B, 2d).
    """
    new = torch.zeros_like(e)
    out = []
    for a in range(d):
        axis, n = a + 1, e.shape[a + 1]
        plus, minus = e * p[:, 2 * a], e * p[:, 2 * a + 1]
        out.append(plus.narrow(axis, n - 1, 1).flatten(1).sum(-1))    # crossed face +a
        out.append(minus.narrow(axis, 0, 1).flatten(1).sum(-1))       # crossed face −a
        new.narrow(axis, 1, n - 1).add_(plus.narrow(axis, 0, n - 1))
        new.narrow(axis, 0, n - 1).add_(minus.narrow(axis, 1, n - 1))
    return new, torch.stack(out, -1)


class Hipercubo(nn.Module):
    """The hypercube. Energy keeps moving until it leaves; the whole trip is solved exactly.

    leak: every cell sends at least this fraction of its energy evenly in all 2d
    directions. A closed loop (two cells passing everything back and forth) could
    otherwise hold energy forever; with the leak, all the energy always leaves and
    the answer is a true split among the faces.
    """

    def __init__(self, d, n=2, leak=1e-4):
        super().__init__()
        self.d, self.n, self.leak = d, n, leak
        self.logits = nn.Parameter(torch.randn((2 * d,) + (n,) * d) * 0.1)

    def routing(self):
        """Fraction each cell sends in each direction (2d, n, …, n)."""
        return (1 - self.leak) * F.softmax(self.logits, 0) + self.leak / (2 * self.d)

    def matrix(self):
        """(cells, 2d): where the energy born in each cell drains to, over the whole trip.

        Routing is linear in the energy, so one step is a matrix Q (cell → cell)
        plus R (cell → face). Summing every step, the energy that leaves is
        (I + Q + Q² + …) R = (I − Q)⁻¹ R: one linear solve, no step count.
        """
        cells = self.n ** self.d
        eye = torch.eye(cells, device=self.logits.device, dtype=self.logits.dtype)
        Q, R = step(eye.view(cells, *[self.n] * self.d), self.routing()[None], self.d)
        A = eye - Q.reshape(cells, cells)
        if A.device.type == "mps":                      # no MPS gradient for solve yet: solve on the CPU
            M = torch.linalg.solve(A.cpu(), R.cpu()).to(A.device)
        else:
            M = torch.linalg.solve(A, R)
        return M / M.sum(-1, keepdim=True)              # rows sum to 1 exactly; this only removes rounding

    def forward(self, e):
        """Fraction of the energy that leaves through each face (B, 2d)."""
        total = e.flatten(1).sum(-1, keepdim=True).clamp_min(1e-8)
        return e.flatten(1) @ self.matrix() / total


class Neuron(nn.Module):
    """Pieces → blobs of energy → hypercube → faces."""

    def __init__(self, d=8, n=2, classes=16, buckets=200_000, spread=0.3, leak=1e-4):
        super().__init__()
        assert classes <= 2 * d, f"{classes} classes do not fit in the {2 * d} faces of a {d}D hypercube"
        self.d, self.n, self.classes = d, n, classes
        self.hipercubo = Hipercubo(d, n, leak)
        self.table = nn.Embedding(buckets, d + 2)        # per piece: center (d), width, dose
        with torch.no_grad():
            self.table.weight[:, :d].normal_(0, spread)
            self.table.weight[:, d:].zero_()
        self.scale = nn.Parameter(torch.tensor(10.0))    # temperature of the answer
        axes = torch.meshgrid(*[torch.arange(n, dtype=torch.float32) - (n - 1) / 2] * d, indexing="ij")
        self.register_buffer("pos", torch.stack(axes, -1).view(-1, d))    # (cells, d)

    def blob(self, P):
        """Parameters (T, d + 2) → energy (T, cells): a gaussian whose mass is the dose."""
        d, n = self.d, self.n
        center = torch.tanh(P[:, :d]) * (n - 1) / 2
        width = 0.4 + F.softplus(P[:, d]) * n / 4
        dose = F.softplus(P[:, d + 1])
        dist2 = (self.pos ** 2).sum(-1)[None] - 2 * center @ self.pos.T + (center ** 2).sum(-1, keepdim=True)
        f = torch.exp(-dist2.clamp_min(0) / (2 * width[:, None] ** 2))
        return f / f.sum(-1, keepdim=True).clamp_min(1e-12) * dose[:, None]

    def forward(self, pieces, sample, B):
        """pieces: ids (T,), sample: which sample each piece belongs to (T,), B: number of samples."""
        m = self.blob(self.table(pieces))
        e = m.new_zeros(B, m.shape[1]).index_add_(0, sample, m)
        frac = e @ self.hipercubo.matrix() / e.sum(-1, keepdim=True).clamp_min(1e-8)
        return frac[:, :self.classes] * self.scale


def batch(samples):
    """List of samples (each a list of ids) → input of the Neuron."""
    ids = [i for s in samples for i in s]
    owner = [k for k, s in enumerate(samples) for _ in s]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(owner, dtype=torch.long), len(samples)


if __name__ == "__main__":
    torch.manual_seed(0)
    for d in (2, 4, 8):
        M = Hipercubo(d, n=2).matrix().detach()
        print(f"{d}D · {2 ** d:>3} cells · {2 * d:>2} faces · energy that leaves: "
              f"{M.sum(-1).min():.6f} to {M.sum(-1).max():.6f} (1 = all of it)")
        assert (M.sum(-1) - 1).abs().max() < 1e-4
    loop = Hipercubo(1, n=2)                             # two cells passing everything to each other
    with torch.no_grad():
        loop.logits[:] = torch.tensor([[20., -20.], [-20., 20.]])
    M = loop.matrix().detach()
    print(f"closed loop in 1D · energy that leaves: {M.sum(-1).min():.6f} (the leak lets it out)")
    assert (M.sum(-1) - 1).abs().max() < 1e-4
    ids, owner, B = batch([[3, 7], []])                  # an empty sample is allowed: it gets no energy
    out = Neuron(d=4, classes=8, buckets=16)(ids, owner, B)
    assert out.shape == (2, 8) and torch.isfinite(out).all()
    print("batch with an empty sample: ok")
