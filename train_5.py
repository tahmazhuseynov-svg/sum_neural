import argparse
import json
import os

import torch
import torch.nn as nn

from model_5 import IN_SCALE, MODEL_PATH, OUT_SCALE, SumNet5

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=100, help="bu run-da nece epoch train olunsun")
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--reset", action="store_true", help="movcud modeli silib sifirdan basla")
args = parser.parse_args()

if args.reset and os.path.exists(MODEL_PATH):
    os.remove(MODEL_PATH)
    print("Kohne model silindi.")

with open("dataset.json") as f:
    data = json.load(f)

X = torch.tensor([[d["a"] / IN_SCALE, d["b"] / IN_SCALE] for d in data], dtype=torch.float32)
y = torch.tensor([[d["sum"] / OUT_SCALE] for d in data], dtype=torch.float32)

model = SumNet5()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
total_epochs = 0

if os.path.exists(MODEL_PATH):
    ckpt = torch.load(MODEL_PATH)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    total_epochs = ckpt["total_epochs"]
    print(f"Movcud model yuklendi ({total_epochs} epoch evvelceden train olunub).")
else:
    print("Yeni model yaradildi.")

loss_fn = nn.MSELoss()
torch.manual_seed(0)
batch = 32

for epoch in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(len(X))
    for i in range(0, len(X), batch):
        idx = perm[i:i + batch]
        optimizer.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        optimizer.step()
    if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
        model.eval()
        with torch.no_grad():
            mae = (model(X) - y).abs().mean().item() * OUT_SCALE
        print(f"epoch {epoch}/{args.epochs}  orta xeta (MAE): {mae:.4f}")

total_epochs += args.epochs
torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "total_epochs": total_epochs}, MODEL_PATH)
print(f"Model saxlanildi: {MODEL_PATH} (umumi {total_epochs} epoch)")

