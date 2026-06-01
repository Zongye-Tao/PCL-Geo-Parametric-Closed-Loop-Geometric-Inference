# outer_dataset.py
import torch
from torch.utils.data import Dataset

from renderer import draw_circle_batch
from outer_utils import build_heatmap_and_scale, resize_to_128


class OuterDataset(Dataset):
    def __init__(self, num_samples=5000, img_size=192, seed=42):
        self.num_samples = num_samples
        self.img_size = img_size

        g = torch.Generator().manual_seed(seed)

        self.images = []
        self.heatmaps = []
        self.scales = []
        self.big_images = []

        for _ in range(num_samples):
            # 在大图坐标系中采样，保证圆完整在图内
            r = torch.empty(1).uniform_(8.0, self.img_size / 4, generator=g).item()
            cx = torch.empty(1).uniform_(r, self.img_size - r, generator=g).item()
            cy = torch.empty(1).uniform_(r, self.img_size - r, generator=g).item()

            params = torch.tensor([[cx, cy, r]], dtype=torch.float32)

            # 直接在大图分辨率上画
            img = draw_circle_batch(params, image_size=self.img_size)

            # 外环输入
            img_small = resize_to_128(img)[0]  # [1,128,128]

            # 标签映射到 128 坐标系
            cx_small = cx * 128.0 / self.img_size
            cy_small = cy * 128.0 / self.img_size
            r_small = r * 128.0 / self.img_size

            heatmap, scale = build_heatmap_and_scale(cx_small, cy_small, r_small)

            # scale 归一化
            scale = scale / 128.0

            self.images.append(img_small.float())
            self.heatmaps.append(torch.tensor(heatmap, dtype=torch.float32))
            self.scales.append(torch.tensor(scale, dtype=torch.float32))
            self.big_images.append(img[0].float())  # [1,H,W]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return (
            self.images[idx],
            self.heatmaps[idx],
            self.scales[idx],
            self.big_images[idx],
        )