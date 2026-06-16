import torch.nn as nn
from config import CONTEXT_STEPS, PREDICT_STEPS

class PhysicsModel(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CONTEXT_STEPS * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, PREDICT_STEPS * 2)
        )

    def forward(self, x):
        return self.net(x.flatten(start_dim=1)).reshape(-1, PREDICT_STEPS, 2)
