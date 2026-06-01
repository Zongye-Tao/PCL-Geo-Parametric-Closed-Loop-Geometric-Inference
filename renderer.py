import torch


def make_meshgrid(image_size: int, device: torch.device):
    ys = torch.arange(image_size, device=device).float()
    xs = torch.arange(image_size, device=device).float()
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return xx, yy


def draw_circle_batch(params: torch.Tensor, image_size: int = 128, line_width: float = 2.0) -> torch.Tensor:
    """
    params: [B, 3] -> (cx, cy, r)
    返回: [B, 1, H, W], 白底黑边圆
    """
    device = params.device
    batch = params.shape[0]

    xx, yy = make_meshgrid(image_size, device)
    xx = xx.unsqueeze(0).expand(batch, -1, -1)
    yy = yy.unsqueeze(0).expand(batch, -1, -1)

    cx = params[:, 0].view(-1, 1, 1)
    cy = params[:, 1].view(-1, 1, 1)
    r = params[:, 2].view(-1, 1, 1).clamp(min=2.0)

    dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + 1e-8)
    edge_distance = torch.abs(dist - r)
    ring = torch.exp(-(edge_distance ** 2) / (2 * (line_width / 2.0) ** 2))

    img = 1.0 - ring
    img = img.clamp(0.0, 1.0)
    return img.unsqueeze(1)


def clamp_params(params: torch.Tensor, image_size: int = 128, margin: float = 4.0) -> torch.Tensor:
    out = params.clone()
    max_r = (image_size / 2.0) - margin
    out[:, 2] = out[:, 2].clamp(min=5.0, max=max_r)

    r = out[:, 2]
    out[:, 0] = out[:, 0].clamp(min=r + margin, max=image_size - r - margin)
    out[:, 1] = out[:, 1].clamp(min=r + margin, max=image_size - r - margin)
    return out