# advanced_vis_utils.py
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import imageio.v2 as imageio


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().float()

    if len(x.shape) == 4:
        x = x[0, 0]
    elif len(x.shape) == 3:
        x = x[0]

    return x.numpy()


def draw_crop_box(ax, crop_cx, crop_cy, crop_size, color="red", linewidth=2):
    x0 = crop_cx - crop_size / 2.0
    y0 = crop_cy - crop_size / 2.0
    rect = Rectangle(
        (x0, y0),
        crop_size,
        crop_size,
        fill=False,
        edgecolor=color,
        linewidth=linewidth
    )
    ax.add_patch(rect)
    ax.plot(crop_cx, crop_cy, "o", color=color, markersize=4)


def draw_circle(ax, cx, cy, r, color="lime", linewidth=2):
    circ = Circle(
        (cx, cy),
        r,
        fill=False,
        edgecolor=color,
        linewidth=linewidth
    )
    ax.add_patch(circ)
    ax.plot(cx, cy, "o", color=color, markersize=4)


def save_summary_figure(
    img_big,
    img_small,
    heatmap,
    u,
    v,
    crop_cx,
    crop_cy,
    crop_size,
    patch,
    inner_syn_img,
    pred_global,
    save_path="advanced_pipeline_summary.png"
):
    big_np = to_np(img_big)
    small_np = to_np(img_small)
    heat_np = to_np(heatmap)
    patch_np = to_np(patch)
    syn_np = to_np(inner_syn_img) if inner_syn_img is not None else None

    if hasattr(pred_global, "detach"):
        pred_global = pred_global.detach().cpu().float().view(-1).numpy()
    pred_cx, pred_cy, pred_r = pred_global.tolist()

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))

    # 1 原图
    ax = axes[0, 0]
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("1. Original Big Image")
    ax.set_aspect('equal')
    ax.axis("on")

    # 2 resize图
    ax = axes[0, 1]
    ax.imshow(small_np, cmap="gray", vmin=0, vmax=1)
    ax.plot(v, u, "ro", markersize=5)
    ax.set_title("2. Resized 128x128 + Pred Center")
    ax.set_aspect('equal')
    ax.axis("on")
    

    # 3 heatmap
    ax = axes[0, 2]
    ax.imshow(small_np, cmap="gray", vmin=0, vmax=1)
    ax.imshow(heat_np, cmap="jet", alpha=0.45)
    ax.plot(v, u, "wo", markersize=5)
    ax.set_title("3. Outer Heatmap Overlay")
    ax.set_aspect('equal')
    ax.axis("on")

    # 4 原图红框
    ax = axes[0, 3]
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    draw_crop_box(ax, crop_cx, crop_cy, crop_size, color="red", linewidth=2.5)
    ax.set_title("4. Mapped Crop on Big Image")
    ax.set_aspect('equal')
    ax.axis("on")

    # 5 patch
    ax = axes[1, 0]
    ax.imshow(patch_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("5. Patch Sent to Inner Loop")
    ax.set_aspect('equal')
    ax.axis("on")

    # 6 内环重建
    ax = axes[1, 1]
    if syn_np is not None:
        ax.imshow(syn_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("6. Inner Final Reconstruction")
    ax.set_aspect('equal')
    ax.axis("on")

    # 7 patch vs reconstruction
    ax = axes[1, 2]
    ax.imshow(patch_np, cmap="gray", vmin=0, vmax=1)
    if syn_np is not None:
        ax.imshow(syn_np, cmap="jet", alpha=0.25)
    ax.set_title("7. Patch / Reconstruction Overlay")
    ax.set_aspect('equal')
    ax.axis("on")

    # 8 最终预测回写
    ax = axes[1, 3]
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    draw_crop_box(ax, crop_cx, crop_cy, crop_size, color="red", linewidth=1.5)
    draw_circle(ax, pred_cx, pred_cy, pred_r, color="lime", linewidth=2.5)
    ax.set_title("8. Final Prediction on Big Image")
    ax.set_aspect('equal')
    ax.axis("on")

    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)

def _save_frame(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)

def make_pipeline_gif(
    img_big,
    img_small,
    heatmap,
    u,
    v,
    crop_cx,
    crop_cy,
    crop_size,
    patch,
    inner_syn_img,
    pred_global,
    save_path="advanced_pipeline.gif"
):
    big_np = to_np(img_big)
    small_np = to_np(img_small)
    heat_np = to_np(heatmap)
    patch_np = to_np(patch)
    syn_np = to_np(inner_syn_img) if inner_syn_img is not None else None

    if hasattr(pred_global, "detach"):
        pred_global = pred_global.detach().cpu().float().view(-1).numpy()
    pred_cx, pred_cy, pred_r = pred_global.tolist()

    frame_paths = []
    tmp_dir = "_adv_vis_frames"
    os.makedirs(tmp_dir, exist_ok=True)

    # frame 1: 原图
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Step 1: Original Big Image (192x192)")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f1.png")
    _save_frame(fig, p)
    frame_paths += [p] * 8

    # frame 2: resize图
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(small_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Step 2: Resize Big Image to 128x128")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f2.png")
    _save_frame(fig, p)
    frame_paths += [p] * 8

    # frame 3: resize图 + 热力图
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(small_np, cmap="gray", vmin=0, vmax=1)
    ax.imshow(heat_np, cmap="jet", alpha=0.45)
    ax.plot(v, u, "wo", markersize=6)
    ax.set_title("Step 3: Outer Attention Heatmap + Predicted Center")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f3.png")
    _save_frame(fig, p)
    frame_paths += [p] * 10

    # frame 4: 映射回原图
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    draw_crop_box(ax, crop_cx, crop_cy, crop_size, color="red", linewidth=2.5)
    ax.set_title("Step 4: Map Predicted Center/Scale Back to Big Image")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f4.png")
    _save_frame(fig, p)
    frame_paths += [p] * 10

    # frame 5: patch
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(patch_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Step 5: Crop Patch and Send to Inner Loop")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f5.png")
    _save_frame(fig, p)
    frame_paths += [p] * 10

    # frame 6: reconstruction
    fig, ax = plt.subplots(figsize=(5, 5))
    if syn_np is not None:
        ax.imshow(syn_np, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Step 6: Inner Loop Final Reconstruction")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f6.png")
    _save_frame(fig, p)
    frame_paths += [p] * 10

    # frame 7: patch vs recon
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(patch_np, cmap="gray", vmin=0, vmax=1)
    if syn_np is not None:
        ax.imshow(syn_np, cmap="jet", alpha=0.25)
    ax.set_title("Step 7: Compare Patch and Reconstruction")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f7.png")
    _save_frame(fig, p)
    frame_paths += [p] * 10

    # frame 8: 最终回写
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(big_np, cmap="gray", vmin=0, vmax=1)
    draw_crop_box(ax, crop_cx, crop_cy, crop_size, color="red", linewidth=1.5)
    draw_circle(ax, pred_cx, pred_cy, pred_r, color="lime", linewidth=2.5)
    ax.set_title("Step 8: Final Prediction Mapped Back to Big Image")
    ax.axis("on")
    p = os.path.join(tmp_dir, "f8.png")
    _save_frame(fig, p)
    frame_paths += [p] * 14

    images = [imageio.imread(fp) for fp in frame_paths]
    imageio.mimsave(save_path, images, duration=0.18)