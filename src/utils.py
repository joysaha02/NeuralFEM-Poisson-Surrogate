import torch
import matplotlib.pyplot as plt


def plot_field(coords, u, title="", save_path=None):
    """
    coords: (N, 2) tensor
    u:      (N, 1) tensor
    """
    coords = coords.detach().cpu().numpy()
    u = u.detach().cpu().numpy().reshape(-1)

    xs = sorted(set(coords[:, 0]))
    ys = sorted(set(coords[:, 1]))
    Nx, Ny = len(xs), len(ys)

    X = coords[:, 0].reshape(Nx, Ny)
    Y = coords[:, 1].reshape(Nx, Ny)
    U = u.reshape(Nx, Ny)

    plt.figure(figsize=(5, 4))
    cp = plt.contourf(X, Y, U, levels=50)
    plt.colorbar(cp)
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.close()

