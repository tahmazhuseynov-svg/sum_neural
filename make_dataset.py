import json
import random

random.seed(42)
data = []
for _ in range(1000):
    a = round(random.uniform(0, 100), 2)
    b = round(random.uniform(0, 100), 2)
    data.append({"a": a, "b": b, "sum": round(a + b, 2)})

with open("dataset.json", "w") as f:
    json.dump(data, f, indent=1)
print("dataset.json yazildi:", len(data), "numune")
