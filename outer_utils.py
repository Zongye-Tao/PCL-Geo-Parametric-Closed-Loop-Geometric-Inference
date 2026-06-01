# outer_utils.py
import torch
import numpy as np
import torch.nn.functional as F


def gaussian_2d(shape, center, sigma=4):
    h, w = shape
    y = np.arange(0, h)
    x = np.arange(0, w)
    yy, xx = np.meshgrid(y, x, indexing='ij')

    cy, cx = center
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return g


def build_heatmap_and_scale(cx, cy, r, img_size=128, k=2.0, sigma=3):
    heatmap = gaussian_2d((img_size, img_size), (cy, cx), sigma=sigma)
    scale = np.ones((img_size, img_size), dtype=np.float32) * (2 * r * k)
    return heatmap.astype(np.float32), scale.astype(np.float32)


def resize_to_128(img):
    return F.interpolate(img, size=(128, 128), mode='bilinear', align_corners=False)


def map_to_original(u, v, s, original_size):
    scale = original_size / 128.0
    cx = u * scale
    cy = v * scale
    s_big = s * scale
    return cx, cy, s_big


def crop_with_padding(img, cx, cy, size):
    """
    img: [1,1,H,W]
    cx, cy, size: 原图坐标系
    返回: [1,1,128,128]
    """
    _, _, H, W = img.shape
    half = size / 2.0

    x1 = int(round(cx - half))
    y1 = int(round(cy - half))
    x2 = int(round(cx + half))
    y2 = int(round(cy + half))

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - W)
    pad_b = max(0, y2 - H)

    # 白色 padding
    img = F.pad(img, (pad_l, pad_r, pad_t, pad_b), mode="constant", value=1.0)

    x1 += pad_l
    x2 += pad_l
    y1 += pad_t
    y2 += pad_t

    patch = img[:, :, y1:y2, x1:x2]
    patch = resize_to_128(patch)
    return patch