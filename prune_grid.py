import argparse
import copy

import torch

from model_grid import DEPTH, WIDTH, GridNet, fit, load_dataset, mae, make_eval_set

p = argparse.ArgumentParser()
p.add_argument("--tol", type=float, default=0.5, help="qebul olunan maks. test MAE (0-200 miqyasinda)")
p.add_argument("--ft-epochs", type=int, default=20, help="her silmeden sonra fine-tune epoch sayi")
p.add_argument("--src", default="model_grid.pt")
p.add_argument("--out", default="model_grid_pruned.pt")
args = p.parse_args()

torch.manual_seed(0)
X, y = load_dataset()
Xe, ye = make_eval_set()
model = GridNet()
ck = torch.load(args.src)
model.load_state_dict(ck["model"])
model.eval()


def alive():
    return [int(model.mask(i).sum()) for i in range(DEPTH)]


base = mae(model, Xe, ye)
print(f"Baslangic: {ck['total_epochs']} epoch, test MAE = {base:.4f}, neyron/layer = {alive()}\n")

# 1) Orijinal sebekede neyron izleme
with torch.no_grad():
    _, acts = model(X, return_acts=True)
print("=== ORIJINAL 5x5: NEYRON IZLEME ===")
print("tetik% = >0 olan numune payi | yuk% = orta aktivasiya*cixan|w| (layer daxilinde pay)")
print("zerer = bu neyron sondurulende test MAE artimi\n")
layers = list(model.hidden) + [model.out]
for i in range(DEPTH):
    out_w = layers[i + 1].weight.data.abs().sum(dim=0)
    load = acts[i].mean(dim=0) * out_w
    share = load / load.sum().clamp(min=1e-12) * 100
    print(f"Layer{i+1}:  neyron | tetik% | orta | yuk% | zerer")
    for n in range(WIDTH):
        pct = (acts[i][:, n] > 0).float().mean().item() * 100
        model.mask(i)[n] = 0
        dmg = mae(model, Xe, ye) - base
        model.mask(i)[n] = 1
        tag = "  OLU" if pct < 1 else ("  lazimsiz" if dmg < 0.05 else "")
        print(f"  N{n}: {pct:6.1f}% | {acts[i][:, n].mean():.4f} | {share[n]:5.1f}% | {dmg:+9.4f}{tag}")
    print()

# 2) Gozlu budama: en az zerer veren neyronu sil, fine-tune et, tekrarla
print(f"=== BUDAMA (tol={args.tol}, her addimda {args.ft_epochs} epoch fine-tune) ===")
print("addim | silinen | test MAE | neyron/layer | cemi")
best = (copy.deepcopy(model.state_dict()), alive(), base)
step = 0
while sum(alive()) > DEPTH:
    cands = []
    for i in range(DEPTH):
        if model.mask(i).sum() <= 1:
            continue  # layer bosalmasin
        for n in range(WIDTH):
            if model.mask(i)[n] == 1:
                model.mask(i)[n] = 0
                cands.append((mae(model, X, y), i, n))
                model.mask(i)[n] = 1
    if not cands:
        break
    _, i, n = min(cands)
    model.mask(i)[n] = 0
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    fit(model, opt, X, y, args.ft_epochs)
    step += 1
    m = mae(model, Xe, ye)
    print(f"{step:5d} | L{i+1}N{n}    | {m:8.4f} | {alive()} | {sum(alive())}")
    if m <= args.tol:
        best = (copy.deepcopy(model.state_dict()), alive(), m)
    elif m > args.tol * 4:
        break

state, shape, m = best
model.load_state_dict(state)
torch.save({"model": state, "total_epochs": ck["total_epochs"], "pruned_shape": shape}, args.out)
print(f"\n=== NETICE ===")
print(f"Tol={args.tol} sertini odeyen en kicik sebeke: neyron/layer = {shape}, cemi {sum(shape)} neyron, test MAE = {m:.4f}")
print(f"Aktiv layer sayi: {sum(1 for s in shape if s > 0)}  (1 neyronlu layerler yalniz 'kecid' rolundadir)")
print(f"Saxlanildi: {args.out}")
