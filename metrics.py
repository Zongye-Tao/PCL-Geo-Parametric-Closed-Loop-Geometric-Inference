import torch


def image_mse(x1: torch.Tensor, x2: torch.Tensor) -> float:
    return ((x1 - x2) ** 2).mean().item()


def _edge_mask(img: torch.Tensor, threshold: float = 0.92) -> torch.Tensor:
    """
    白底黑边圆：黑边区域数值更低。
    所以用 img < threshold 近似提取边缘。
    输入: [B,1,H,W] 或 [1,H,W]
    输出: bool mask
    """
    return img < threshold


def edge_iou(x1: torch.Tensor, x2: torch.Tensor, threshold: float = 0.92) -> float:
    m1 = _edge_mask(x1, threshold=threshold)
    m2 = _edge_mask(x2, threshold=threshold)
    inter = (m1 & m2).float().sum().item()
    union = (m1 | m2).float().sum().item()
    if union == 0:
        return 1.0
    return inter / union


def edge_f1(x1: torch.Tensor, x2: torch.Tensor, threshold: float = 0.92) -> float:
    m1 = _edge_mask(x1, threshold=threshold)
    m2 = _edge_mask(x2, threshold=threshold)
    tp = (m1 & m2).float().sum().item()
    fp = (m2 & ~m1).float().sum().item()
    fn = (m1 & ~m2).float().sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)