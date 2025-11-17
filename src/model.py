import torch.nn as nn


class MLP2D(nn.Module):
    """
    Simple fully-connected network:
    input: (x, y)
    output: u_hat(x, y)
    """
    def __init__(self, in_dim=2, hidden_dim=128, num_layers=4, out_dim=1):
        super().__init__()
        layers = []
        dim_prev = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(dim_prev, hidden_dim))
            layers.append(nn.Tanh())
            dim_prev = hidden_dim
        layers.append(nn.Linear(dim_prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, coords):
        # coords: (N_points, 2)
        return self.net(coords)   # (N_points, 1)

