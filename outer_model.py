# outer_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class OuterNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = ConvBlock(1, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)

        self.pool = nn.MaxPool2d(2)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = ConvBlock(64, 32)

        # 输出
        self.heatmap_head = nn.Conv2d(32, 1, 1)
        self.scale_head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        # encoder
        e1 = self.enc1(x)         # 128
        e2 = self.enc2(self.pool(e1))  # 64
        e3 = self.enc3(self.pool(e2))  # 32

        # decoder
        d1 = self.up1(e3)
        d1 = torch.cat([d1, e2], dim=1)
        d1 = self.dec1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2)

        heatmap = torch.sigmoid(self.heatmap_head(d2))
        scale = F.relu(self.scale_head(d2)) + 1e-6  # 防止0

        return heatmap, scale