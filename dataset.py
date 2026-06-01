import random
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from renderer import draw_circle_batch, clamp_params


class ObservationDataset(Dataset):
    """
    真实 observation dataset {x_i}
    这里我们先用程序随机生成多张圆图，模拟论文里的 observation 数据集。
    """
    def __init__(
        self,
        num_samples: int,
        image_size: int,
        line_width: int,
        min_radius: float,
        max_radius: float,
        margin: float,
        seed: int = 42,
    ):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        params_list = []
        for _ in range(num_samples):
            r = torch.empty(1).uniform_(min_radius, max_radius, generator=g).item()
            cx = torch.empty(1).uniform_(r + margin, image_size - r - margin, generator=g).item()
            cy = torch.empty(1).uniform_(r + margin, image_size - r - margin, generator=g).item()
            params_list.append([cx, cy, r])

        self.gt_params = torch.tensor(params_list, dtype=torch.float32)
        self.images = draw_circle_batch(
            self.gt_params,
            image_size=image_size,
            line_width=line_width,
        ).cpu()

    def __len__(self):
        return len(self.gt_params)

    def __getitem__(self, idx):
        return self.images[idx].float(), self.gt_params[idx].float()


class SyntheticPairDataset(Dataset):
    def __init__(self, samples: List[Tuple[torch.Tensor, torch.Tensor]]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, z = self.samples[idx]
        return x.float(), z.float()


class HistoricalBuffer:
    def __init__(self):
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def update(self, new_samples: List[Tuple[torch.Tensor, torch.Tensor]], keep_ratio: float):
        if len(self.samples) > 0:
            keep_n = int(len(self.samples) * keep_ratio)
            if keep_n > 0:
                self.samples = random.sample(self.samples, keep_n)
            else:
                self.samples = []
        self.samples.extend(new_samples)

    def get_dataset(self) -> SyntheticPairDataset:
        return SyntheticPairDataset(self.samples)