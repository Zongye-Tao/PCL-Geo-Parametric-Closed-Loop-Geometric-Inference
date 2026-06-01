import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


@torch.no_grad()
def save_comparison(real_img, syn_img, pred_params, gt_params, save_path: Path, title: str = ""):
    real_img = real_img.squeeze().cpu().numpy()
    syn_img = syn_img.squeeze().cpu().numpy()
    pred_params = pred_params.detach().cpu().numpy().tolist()
    gt_params = gt_params.detach().cpu().numpy().tolist()

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(real_img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Real image")
    axes[0].axis("off")

    axes[1].imshow(syn_img, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Synthesized image")
    axes[1].axis("off")

    title_text = (
        f"{title}\n"
        f"pred=(cx={pred_params[0]:.2f}, cy={pred_params[1]:.2f}, r={pred_params[2]:.2f}) | "
        f"gt=(cx={gt_params[0]:.2f}, cy={gt_params[1]:.2f}, r={gt_params[2]:.2f})"
    )
    fig.suptitle(title_text)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_curve(values, ylabel: str, save_path: Path):
    plt.figure(figsize=(6, 4))
    plt.plot(values)
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()