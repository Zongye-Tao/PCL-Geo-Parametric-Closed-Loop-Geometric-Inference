# outer_inner_bridge.py
import torch


def patch_params_to_global(pred_patch, crop_center_x, crop_center_y, crop_size, patch_size=128):
    """
    pred_patch: (cx_patch, cy_patch, r_patch)，patch坐标系
    crop_center_x, crop_center_y, crop_size: 原图坐标系中的裁剪信息
    """
    if isinstance(pred_patch, torch.Tensor):
        vals = pred_patch.detach().float().cpu().view(-1)
        cx_patch, cy_patch, r_patch = vals[0].item(), vals[1].item(), vals[2].item()
    else:
        cx_patch, cy_patch, r_patch = pred_patch

    scale = crop_size / float(patch_size)

    x0 = crop_center_x - crop_size / 2.0
    y0 = crop_center_y - crop_size / 2.0

    cx_global = x0 + cx_patch * scale
    cy_global = y0 + cy_patch * scale
    r_global = r_patch * scale

    return torch.tensor([cx_global, cy_global, r_global], dtype=torch.float32)