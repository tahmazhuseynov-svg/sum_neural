import argparse
import os

import torch

from model_grid import MODEL_PATH, GridNet, fit, load_dataset, mae, make_eval_set

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=100, help="bu run-da nece epoch train olunsun")
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--seed", type=int, default=0, help="ilk cekilerin random toxumu")
p.add_argument("--reset", action="store_true", help="movcud modeli silib sifirdan basla")
args = p.parse_args()

if args.reset and os.path.exists(MODEL_PATH):
    os.remove(MODEL_PATH)
    print("Kohne model silindi.")

torch.manual_seed(args.seed)
X, y = load_dataset()
Xe, ye = make_eval_set()
model = GridNet()
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
total = 0
if os.path.exists(MODEL_PATH):
    ck = torch.load(MODEL_PATH)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    total = ck["total_epochs"]
    print(f"Movcud model yuklendi ({total} epoch evvelceden).")
else:
    print(f"Yeni model yaradildi (seed={args.seed}).")

step = max(1, args.epochs // 10)
for done in range(step, args.epochs + step, step):
    n = min(step, args.epochs - done + step)
    fit(model, opt, X, y, n)
    print(f"epoch {min(done, args.epochs)}/{args.epochs}  train MAE: {mae(model, X, y):.4f}  test MAE: {mae(model, Xe, ye):.4f}")

total += args.epochs
torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "total_epochs": total}, MODEL_PATH)
print(f"Model saxlanildi: {MODEL_PATH} (umumi {total} epoch)")
