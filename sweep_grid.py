import argparse
import statistics

import torch

from model_grid import GridNet, fit, load_dataset, mae, make_eval_set

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--lr", type=float, default=0.01)
args = p.parse_args()

X, y = load_dataset()
Xe, ye = make_eval_set()
res = {}
print(f"Her (layer, neyron) ucun {args.seeds} seed, {args.epochs} epoch. Cedvel: en yaxsi / median test MAE\n")
print("layer\\neyron " + "".join(f"{w:>20}" for w in range(1, 6)))
for d in range(1, 6):
    row = []
    for w in range(1, 6):
        maes = []
        for s in range(args.seeds):
            torch.manual_seed(s)
            m = GridNet(width=w, depth=d)
            fit(m, torch.optim.Adam(m.parameters(), lr=args.lr), X, y, args.epochs)
            maes.append(mae(m, Xe, ye))
        res[(d, w)] = maes
        row.append(f"{min(maes):9.4f}/{statistics.median(maes):<9.4f}")
    print(f"{d:^12} " + "".join(f"{c:>20}" for c in row))
