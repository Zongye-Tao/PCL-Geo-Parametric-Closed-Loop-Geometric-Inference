# vis_utils.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle


def tensor_to_numpy_image(x):
    """
    x:
      [1, H, W] or [H, W] or [1,1,H,W]
    return:
      [H, W] numpy
    """
    if hasattr(x, "detach"):
        x = x.detach().cpu().float()

    if len(x.shape) == 4:
        x = x[0, 0]
    elif len(x.shape) == 3:
        x = x[0]

    return x.numpy()


def draw_crop_box(ax, crop_center_x, crop_center_y, crop_size, color="red", linewidth=2):
    x0 = crop_center_x - crop_size / 2.0
    y0 = crop_center_y - crop_size / 2.0

    rect = Rectangle(
        (x0, y0),
        crop_size,
        crop_size,
        fill=False,
        edgecolor=color,
        linewidth=linewidth
    )
    ax.add_patch(rect)

    # 中心点
    ax.plot(crop_center_x, crop_center_y, marker="o", color=color, markersize=4)


def draw_circle_param(ax, cx, cy, r, color="lime", linewidth=2):
    circ = Circle(
        (cx, cy),
        r,
        fill=False,
        edgecolor=color,
        linewidth=linewidth
    )
    ax.add_patch(circ)
    ax.plot(cx, cy, marker="o", color=color, markersize=4)


def visualize_full_pipeline(
    img_big,
    img_small,
    crop_cx,
    crop_cy,
    crop_size,
    patch,
    inner_syn_img,
    pred_global,
    save_path="outer_inner_vis.png",
    title_prefix=""
):
    """
    img_big:      [1,1,H,W] or [1,H,W]
    img_small:    [1,128,128]
    patch:        [1,1,128,128] or [1,128,128]
    inner_syn_img:[1,1,128,128] or [1,128,128] or None
    pred_global:  [3] => (cx, cy, r)
    """
    big_np = tensor_to_numpy_image(img_big)
    small_np = tensor_to_numpy_image(img_small)
    patch_np = tensor_to_numpy_image(patch)

    syn_np = None
    if inner_syn_img is not None:
        syn_np = tensor_to_numpy_image(inner_syn_img)

    if hasattr(pred_global, "detach"):
        pred_global = pred_global.detach().cpu().float().view(-1).numpy()

    pred_cx, pred_cy, pred_r = pred_global.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    # 1) 原图
    ax = axes[0, 0]
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"{title_prefix}Original Big Image")
    ax.axis("on")

    # 2) 原图 + 红框
    ax = axes[0, 1]
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    draw_crop_box(ax, crop_cx, crop_cy, crop_size, color="red", linewidth=2)
    ax.set_title("Outer Attention on Big Image")
    ax.axis("on")

    # 3) resize 后给外环的输入
    ax = axes[0, 2]
    ax.imshow(small_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Resized Input for Outer Loop (128x128)")
    ax.axis("on")

    # 4) crop 给内环的 patch
    ax = axes[1, 0]
    ax.imshow(patch_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Patch Sent to Inner Loop")
    ax.axis("on")

    # 5) 内环最终重建图
    ax = axes[1, 1]
    if syn_np is not None:
        ax.imshow(syn_np, cmap="gray", vmin=0, vmax=1)
        ax.set_title("Inner Loop Final Reconstruction")
    else:
        ax.text(0.5, 0.5, "No inner_syn_img", ha="center", va="center")
        ax.set_title("Inner Loop Final Reconstruction")
    ax.axis("on")

    # 6) 原图 + 最终预测圆
    ax = axes[1, 2]
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    draw_circle_param(ax, pred_cx, pred_cy, pred_r, color="lime", linewidth=2)
    draw_crop_box(ax, crop_cx, crop_cy, crop_size, color="red", linewidth=1.5)
    ax.set_title("Final Prediction on Big Image")
    ax.axis("on")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)