import random
import sys

import torch

from model_5 import MODEL_PATH, SumNet5, predict

model = SumNet5()
ckpt = torch.load(MODEL_PATH)
model.load_state_dict(ckpt["model"])
print(f"Model yuklendi (umumi {ckpt['total_epochs']} epoch train olunub)\n")

if len(sys.argv) == 3:
    a, b = float(sys.argv[1]), float(sys.argv[2])
    print(f"{a} + {b} = {a + b}  |  model: {predict(model, a, b):.4f}")
    sys.exit()

# Argument verilmeyibse: datasetde olmayan 10 yeni random cutle test
random.seed()
errs = []
for _ in range(10):
    a, b = round(random.uniform(0, 100), 2), round(random.uniform(0, 100), 2)
    p = predict(model, a, b)
    errs.append(abs(p - (a + b)))
    print(f"{a:6.2f} + {b:6.2f} = {a + b:7.2f}  |  model: {p:8.4f}  |  xeta: {errs[-1]:.4f}")
print(f"\nOrta xeta: {sum(errs) / len(errs):.4f}")

