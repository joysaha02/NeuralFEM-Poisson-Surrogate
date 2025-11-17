import os
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm

from dataset import PoissonFEMDataset
from model import MLP2D
from utils import plot_field


def train(
    train_npz="data/train_solutions.npz",
    val_npz="data/val_solutions.npz",
    batch_size=4,
    num_epochs=50,
    lr=1e-3,
    device=None,
    out_dir="outputs",
):
    os.makedirs(out_dir, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = PoissonFEMDataset(train_npz, device=device)
    val_ds   = PoissonFEMDataset(val_npz,   device=device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False)

    model = MLP2D().to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(1, num_epochs + 1):
        # ---- train ----
        model.train()
        train_loss = 0.0
        for coords, u_true in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            # coords is the same for all in batch -> shape (N_points, 2)
            # u_true: (B, N_points, 1)
            optimizer.zero_grad()
            u_pred = model(coords)              # (N_points, 1)
            u_pred = u_pred.unsqueeze(0).expand_as(u_true)
            loss = loss_fn(u_pred, u_true)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * u_true.size(0)

        train_loss /= len(train_ds)

        # ---- validation ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i, (coords, u_true) in enumerate(val_loader):
                u_pred = model(coords)
                loss = loss_fn(u_pred, u_true[0])
                val_loss += loss.item()
                # plot first field
                if epoch == num_epochs and i == 0:
                    plot_field(coords, u_true[0],  title="FEM solution",  save_path=os.path.join(out_dir, "u_true.png"))
                    plot_field(coords, u_pred,      title="NN surrogate", save_path=os.path.join(out_dir, "u_pred.png"))

        val_loss /= len(val_loader)
        print(f"Epoch {epoch}: train_loss={train_loss:.6e}, val_loss={val_loss:.6e}")

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print("Model saved to", os.path.join(out_dir, "model.pt"))


if __name__ == "__main__":
    train()

