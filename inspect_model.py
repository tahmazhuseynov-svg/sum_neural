import json
import sys

import torch

from model import IN_SCALE, MODEL_PATH, OUT_SCALE, SumNet

model = SumNet()
ckpt = torch.load(MODEL_PATH)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Model: {ckpt['total_epochs']} epoch train olunub\n")

lin = [m for m in model.net if isinstance(m, torch.nn.Linear)]
names = ["Layer1 (2->5)", "Layer2 (5->3)", "Output (3->1)"]

# 1) Agirliqlar ve bias-lar
print("=== AGIRLIQLAR ===")
for n, l in zip(names, lin):
    print(f"\n{n}")
    print("weight (setir = bu layerin neyronu, sutun = evvelki layerin girisi):")
    print(l.weight.data.numpy().round(4))
    print("bias:", l.bias.data.numpy().round(4))


def forward_trace(a, b):
    x = torch.tensor([[a / IN_SCALE, b / IN_SCALE]], dtype=torch.float32)
    z1 = lin[0](x); h1 = torch.relu(z1)
    z2 = lin[1](h1); h2 = torch.relu(z2)
    z3 = lin[2](h2)
    return x, z1, h1, z2, h2, z3


# 2) Numune uzre neyron deyerleri
if len(sys.argv) == 3:
    samples = [(float(sys.argv[1]), float(sys.argv[2]))]
else:
    samples = [(10.0, 20.0), (80.0, 90.0)]

with torch.no_grad():
    for a, b in samples:
        x, z1, h1, z2, h2, z3 = forward_trace(a, b)
        print(f"\n=== NUMUNE: {a} + {b} (dogru cavab {a + b}) ===")
        print("normalize giris:", x[0].numpy().round(4))
        print("Layer1 z (relu-dan evvel):", z1[0].numpy().round(4))
        print("Layer1 h (relu-dan sonra):", h1[0].numpy().round(4),
              " -> sonen:", [i for i, v in enumerate(h1[0]) if v <= 0])
        print("Layer2 z:", z2[0].numpy().round(4))
        print("Layer2 h:", h2[0].numpy().round(4),
              " -> sonen:", [i for i, v in enumerate(h2[0]) if v <= 0])
        print("Output z:", z3[0].numpy().round(4), "-> x200 =", round(z3.item() * OUT_SCALE, 4))
        contrib = h2[0] * lin[2].weight.data[0]
        print("Cixisa her L2 neyronun payi (h*w):", contrib.numpy().round(4),
              "+ bias", lin[2].bias.item().__round__(4))

# 3) Butun dataset uzre aktivasiya analizi
with open("dataset.json") as f:
    data = json.load(f)
X = torch.tensor([[d["a"] / IN_SCALE, d["b"] / IN_SCALE] for d in data], dtype=torch.float32)
with torch.no_grad():
    _, z1, h1, z2, h2, _ = forward_trace(X[:, 0:1].T[0] * IN_SCALE, X[:, 1:2].T[0] * IN_SCALE) \
        if False else (None, *[None] * 5)
    z1 = lin[0](X); h1 = torch.relu(z1)
    z2 = lin[1](h1); h2 = torch.relu(z2)

print(f"\n=== AKTIVASIYA ANALIZI ({len(X)} numune) ===")
for title, h in [("Layer1", h1), ("Layer2", h2)]:
    print(f"\n{title}: neyron | tetiklenme % | orta deyer | maks")
    for i in range(h.shape[1]):
        col = h[:, i]
        pct = (col > 0).float().mean().item() * 100
        flag = "  <-- OLU (hec tetiklenmir)" if pct == 0 else ("  <-- hemise aktiv (xetti)" if pct == 100 else "")
        print(f"  N{i}: {pct:6.1f}% | {col.mean().item():.4f} | {col.max().item():.4f}{flag}")
