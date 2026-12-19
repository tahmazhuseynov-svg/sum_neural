import torch
import torch.nn as nn

IN_SCALE = 100.0   # girisler 0-100 -> 0-1
OUT_SCALE = 200.0  # cixis 0-200 -> 0-1
MODEL_PATH = "model_5.pt"


class SumNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 5), nn.ReLU(),
            nn.Linear(5, 5), nn.ReLU(),
            nn.Linear(5, 3), nn.ReLU(),
            nn.Linear(3, 1),
        )

    def forward(self, x):
        return self.net(x)


def predict(model, a, b):
    model.eval()
    with torch.no_grad():
        x = torch.tensor([[a / IN_SCALE, b / IN_SCALE]], dtype=torch.float32)
        return model(x).item() * OUT_SCALE

