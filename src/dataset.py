import numpy as np
import torch
from torch.utils.data import Dataset


class PoissonFEMDataset(Dataset):
    """
    Dataset of FEM solutions for the 2D Poisson equation.

    Each sample:
      input:  (x, y) grid flattened -> (Nx*Ny, 2)
      target: u(x, y) flattened     -> (Nx*Ny, 1)
    We treat each FEM solution as a separate "field".
    """
    def __init__(self, npz_path: str, device="cpu"):
        data = np.load(npz_path)
        self.x = data["x"]        # (Nx,)
        self.y = data["y"]        # (Ny,)
        self.u = data["u"]        # (N_samples, Nx, Ny)

        self.N_samples, self.Nx, self.Ny = self.u.shape
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        coords = np.stack([X, Y], axis=-1)          # (Nx, Ny, 2)
        self.coords = coords.reshape(-1, 2)         # (Nx*Ny, 2)

        self.coords_t = torch.from_numpy(self.coords).float().to(device)
        self.u_t      = torch.from_numpy(self.u.reshape(self.N_samples, -1, 1)).float().to(device)

    def __len__(self):
        return self.N_samples

    def __getitem__(self, idx):
        # returns (coords, field_values) for one FEM solution
        return self.coords_t, self.u_t[idx]

