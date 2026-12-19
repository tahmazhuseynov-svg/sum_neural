import json
import sys

import torch

from model_5 import IN_SCALE, MODEL_PATH, OUT_SCALE, SumNet5

model = SumNet5()
ckpt = torch.load(MODEL_PATH)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Model 2-5-5-3-1: {ckpt['total_epochs']} epoch train olunub\n")

lin = [m for m in model.net if isinstance(m, torch.nn.Linear)]

print("=== AGIRLIQLAR ===")
for k, l in enumerate(lin, 1):
    print(f"\nLayer{k} ({l.in_features}->{l.out_features})  weight (setir = neyron):")
    print(l.weight.data.numpy().round(4))
    print("bias:", l.bias.data.numpy().round(4))


def trace(x):
    zs, hs = [], []
    h = x
    for k, l in enumerate(lin):
        z = l(h)
        h = torch.relu(z) if k < len(lin) - 1 else z
        zs.append(z); hs.append(h)
    return zs, hs


samples = [(float(sys.argv[1]), float(sys.argv[2]))] if len(sys.argv) == 3 else [(10.0, 20.0), (80.0, 90.0)]
with torch.no_grad():
    for a, b in samples:
        x = torch.tensor([[a / IN_SCALE, b / IN_SCALE]], dtype=torch.float32)
        zs, hs = trace(x)
        print(f"\n=== NUMUNE: {a} + {b} (dogru cavab {a + b}) ===")
        print("normalize giris:", x[0].numpy().round(4))
        for k in range(len(lin) - 1):
            dead = [i for i, v in enumerate(hs[k][0]) if v <= 0]
            print(f"Layer{k+1} z:", zs[k][0].numpy().round(4))
            print(f"Layer{k+1} h:", hs[k][0].numpy().round(4), "-> sonen:", dead)
        print("Output z:", zs[-1][0].numpy().round(4), "-> x200 =", round(zs[-1].item() * OUT_SCALE, 4))
        contrib = hs[-2][0] * lin[-1].weight.data[0]
        print("Cixisa son gizli layer neyronlarinin payi (h*w):", contrib.numpy().round(4),
              "bias", round(lin[-1].bias.item(), 4))

with open("dataset.json") as f:
    data = json.load(f)
X = torch.tensor([[d["a"] / IN_SCALE, d["b"] / IN_SCALE] for d in data], dtype=torch.float32)
with torch.no_grad():
    _, hs = trace(X)

print(f"\n=== AKTIVASIYA ANALIZI ({len(X)} numune) ===")
print("tetik% = neyronun >0 oldugu numunelerin payi; cixan |w| = bu neyronun sonraki layera gonderdiyi")
print("agirliqlarin mutleq cemi; yuk = orta aktivasiya * cixan |w|, layer daxilinde % pay\n")
for k in range(len(lin) - 1):
    h = hs[k]
    out_w = lin[k + 1].weight.data.abs().sum(dim=0)
    load = h.mean(dim=0) * out_w
    share = load / load.sum().clamp(min=1e-12) * 100
    n = h.shape[1]
    print(f"Layer{k+1}:  neyron | tetik% | orta | maks | cixan|w| | yuk%")
    for i in range(n):
        col = h[:, i]
        pct = (col > 0).float().mean().item() * 100
        flags = []
        if pct < 5 or out_w[i] < 0.01:
            flags.append("OLU/ISTIFADESIZ")
        elif pct < 50:
            flags.append("nadir tetik")
        if share[i] > 1.5 * 100 / n:
            flags.append("HEDDEN ARTIQ YUKLU")
        print(f"  N{i}: {pct:6.1f}% | {col.mean():.4f} | {col.max():.4f} | {out_w[i]:.4f} | {share[i]:5.1f}%  {' '.join(flags)}")
    print()

