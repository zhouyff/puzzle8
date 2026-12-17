"""DQN 神经网络模块：状态编码、网络结构、加载与 Q 值查询。"""
import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def encode(state):
    """每个位置对数字 1~8 做 one-hot，空格全零，共 9*8=72 维。"""
    x = np.zeros((9, 8), dtype=np.float32)
    for pos, tile in enumerate(state):
        if tile != 0:
            x[pos, tile - 1] = 1.0
    return x.reshape(-1)

class DQN(nn.Module):
    """72 维状态 → 256 → 256 → 4 个动作的 Q 值。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(72, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 4),
        )
    def forward(self, x):
        return self.net(x)

def load_model(path):
    model = DQN().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model

@torch.no_grad()
def q_values(model, state):
    x = torch.tensor(encode(state), dtype=torch.float32, device=DEVICE).unsqueeze(0)
    return model(x).squeeze(0).cpu().numpy()

@torch.no_grad()
def q_score(model, state, legal_ids):
    """混合 A* 的平局评分：只在相同 f 值时使用，取合法动作的最大 Q 值。"""
    qs = q_values(model, state)
    return float(max(qs[a] for a in legal_ids))
