# outer_train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from outer_model import OuterNet
from outer_dataset import OuterDataset


def train():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = OuterNet().to(device)
    dataset = OuterDataset(num_samples=5000, img_size=192, seed=42)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    mse = nn.MSELoss()

    for epoch in range(10):
        model.train()
        epoch_loss = 0.0
        epoch_heat = 0.0
        epoch_scale = 0.0

        for img, heat_gt, scale_gt, img_big in loader:
            img = img.to(device)
            heat_gt = heat_gt.unsqueeze(1).to(device)
            scale_gt = scale_gt.unsqueeze(1).to(device)

            heat_pred, scale_pred = model(img)

            loss_heat = mse(heat_pred, heat_gt)

            mask = (heat_gt > 0.3).float()
            loss_scale = (torch.abs(scale_pred - scale_gt) * mask).sum() / (mask.sum() + 1e-6)

            loss = loss_heat + 0.1 * loss_scale

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_heat += loss_heat.item()
            epoch_scale += loss_scale.item()

        avg_loss = epoch_loss / len(loader)
        avg_heat = epoch_heat / len(loader)
        avg_scale = epoch_scale / len(loader)

        print(f"epoch {epoch} total {avg_loss:.4f} heat {avg_heat:.4f} scale {avg_scale:.4f}")

    torch.save(model.state_dict(), "outer.pth")


if __name__ == "__main__":
    train()