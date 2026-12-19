import json
import random

import torch
import torch.nn as nn

IN_SCALE = 100.0
OUT_SCALE = 200.0
MODEL_PATH = "model_grid.pt"
WIDTH = 5
DEPTH = 5


class GridNet(nn.Module):
    """2 giris -> DEPTH layer x WIDTH neyron -> 1 cixis. mask: 0 = neyron sondurulub (silinib)."""

    def __init__(self, width=WIDTH, depth=DEPTH):
        super().__init__()
        dims = [2] + [width] * depth
        self.hidden = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(depth))
        self.out = nn.Linear(width, 1)
        for i in range(depth):
            self.register_buffer(f"mask{i}", torch.ones(width))

    def mask(self, i):
        return getattr(self, f"mask{i}")

    def forward(self, x, return_acts=False):
        acts = []
        for i, l in enumerate(self.hidden):
            x = torch.relu(l(x)) * self.mask(i)
            acts.append(x)
        y = self.out(x)
        return (y, acts) if return_acts else y


def load_dataset():
    with open("dataset.json") as f:
        data = json.load(f)
    X = torch.tensor([[d["a"] / IN_SCALE, d["b"] / IN_SCALE] for d in data], dtype=torch.float32)
    y = torch.tensor([[d["sum"] / OUT_SCALE] for d in data], dtype=torch.float32)
    return X, y


def make_eval_set(n=1000, seed=123):
    """Train-de istifade olunmayan sabit test seti."""
    r = random.Random(seed)
    pairs = [(r.uniform(0, 100), r.uniform(0, 100)) for _ in range(n)]
    X = torch.tensor([[a / IN_SCALE, b / IN_SCALE] for a, b in pairs], dtype=torch.float32)
    y = torch.tensor([[(a + b) / OUT_SCALE] for a, b in pairs], dtype=torch.float32)
    return X, y


def fit(model, opt, X, y, epochs, batch=32):
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()


def mae(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X) - y).abs().mean().item() * OUT_SCALE
