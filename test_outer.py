import random
import torch
import matplotlib.pyplot as plt

from outer_dataset import OuterDataset
from outer_inference import OuterLoop


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = OuterDataset(num_samples=100, img_size=192, seed=123)
    outer = OuterLoop("outer.pth", device=device)

    indices = random.sample(range(len(dataset)), 8)

    fig, axes = plt.subplots(len(indices), 3, figsize=(9, 3 * len(indices)))

    for row, idx in enumerate(indices):
        img_small, heat_gt, scale_gt, img_big = dataset[idx]
        img_big = img_big.unsqueeze(0).to(device)  # [1,1,192,192]

        patch, (cx, cy, s_big) = outer.run(img_big)

        print(f"idx={idx} pred center=({cx:.2f}, {cy:.2f}) crop={s_big:.2f}")

        axes[row, 0].imshow(img_big[0, 0].cpu().numpy(), cmap="gray")
        axes[row, 0].set_title(f"big image #{idx}")

        axes[row, 1].imshow(img_small[0].cpu().numpy(), cmap="gray")
        axes[row, 1].set_title("outer input 128")

        axes[row, 2].imshow(patch[0, 0].detach().cpu().numpy(), cmap="gray")
        axes[row, 2].set_title("cropped patch")

    plt.tight_layout()
    plt.savefig("outer_random_debug.png")
    print("saved to outer_random_debug.png")


if __name__ == "__main__":
    main()