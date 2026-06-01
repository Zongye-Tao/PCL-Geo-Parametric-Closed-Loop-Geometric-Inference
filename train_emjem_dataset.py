import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from dataset import HistoricalBuffer, ObservationDataset
from metrics import edge_f1, edge_iou, image_mse
from model import CircleInferenceNet
from renderer import clamp_params, draw_circle_batch
from utils import ensure_dir, save_comparison, save_curve, save_json, set_seed
from iterative_inference import solve_single_image_iteratively


def get_device(device_str: str) -> torch.device:
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def sampling_step(model, obs_images, cfg: Config, device: torch.device):
    """
    对一个 observation batch 执行 sampling step：
    - 同一个网络先预测参数中心
    - 然a后混合“局部采样 + 全局探索采样”
    - 生成合成训练对 (x_syn, z)
    """
    model.eval()

    obs_images = obs_images.to(device)
    base_pred = model(obs_images)
    base_pred = clamp_params(base_pred, image_size=cfg.image_size, margin=cfg.margin)

    new_samples = []
    batch_size = obs_images.shape[0]

    for i in range(batch_size):
        center = base_pred[i:i + 1]

        for _ in range(cfg.samples_per_observation):
            use_global = torch.rand(1).item() < cfg.global_explore_ratio

            if use_global:
                eps = torch.tensor(
                    [[
                        torch.randn(1, device=device).item() * cfg.sigma_cx_global,
                        torch.randn(1, device=device).item() * cfg.sigma_cy_global,
                        torch.randn(1, device=device).item() * cfg.sigma_r_global,
                    ]],
                    dtype=torch.float32,
                    device=device,
                )
            else:
                eps = torch.tensor(
                    [[
                        torch.randn(1, device=device).item() * cfg.sigma_cx_local,
                        torch.randn(1, device=device).item() * cfg.sigma_cy_local,
                        torch.randn(1, device=device).item() * cfg.sigma_r_local,
                    ]],
                    dtype=torch.float32,
                    device=device,
                )

            z = center + eps
            z = clamp_params(z, image_size=cfg.image_size, margin=cfg.margin)

            x_syn = draw_circle_batch(
                z,
                image_size=cfg.image_size,
                line_width=cfg.line_width,
            )

            new_samples.append((x_syn.squeeze(0).cpu(), z.squeeze(0).cpu()))

    return new_samples


def train_one_iteration(model, loader, optimizer, device: torch.device, cfg: Config):
    model.train()
    criterion = nn.MSELoss()

    epoch_losses = []
    for _ in range(cfg.epochs_per_iteration):
        batch_losses = []

        for x_batch, z_batch in loader:
            x_batch = x_batch.to(device)
            z_batch = z_batch.to(device)

            pred = model(x_batch)
            loss = criterion(pred, z_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())

        epoch_losses.append(sum(batch_losses) / max(len(batch_losses), 1))

    return sum(epoch_losses) / max(len(epoch_losses), 1)


@torch.no_grad()
def evaluate_dataset(model, obs_dataset, cfg: Config, device: torch.device):
    model.eval()
    loader = DataLoader(obs_dataset, batch_size=256, shuffle=False)

    param_mse_sum = 0.0
    image_mse_sum = 0.0
    edge_iou_sum = 0.0
    edge_f1_sum = 0.0
    n = 0

    saved_example = None

    for obs_imgs, gt_params in loader:
        obs_imgs = obs_imgs.to(device)
        gt_params = gt_params.to(device)

        pred_params = model(obs_imgs)
        pred_params = clamp_params(pred_params, image_size=cfg.image_size, margin=cfg.margin)

        syn_imgs = draw_circle_batch(
            pred_params,
            image_size=cfg.image_size,
            line_width=cfg.line_width,
        )

        batch = obs_imgs.shape[0]

        param_mse_sum += ((pred_params - gt_params) ** 2).mean(dim=1).sum().item()

        for i in range(batch):
            image_mse_sum += image_mse(obs_imgs[i:i + 1], syn_imgs[i:i + 1])
            edge_iou_sum += edge_iou(obs_imgs[i:i + 1], syn_imgs[i:i + 1])
            edge_f1_sum += edge_f1(obs_imgs[i:i + 1], syn_imgs[i:i + 1])

        n += batch

        if saved_example is None:
            saved_example = (
                obs_imgs[0:1].detach().cpu(),
                syn_imgs[0:1].detach().cpu(),
                pred_params[0].detach().cpu(),
                gt_params[0].detach().cpu(),
            )

    metrics = {
        "param_mse": param_mse_sum / n,
        "image_mse": image_mse_sum / n,
        "edge_iou": edge_iou_sum / n,
        "edge_f1": edge_f1_sum / n,
    }

    return metrics, saved_example


def main():
    cfg = Config()
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    out_dir = cfg.output_path
    ensure_dir(out_dir)
    ensure_dir(out_dir / "comparisons")
    ensure_dir(out_dir / "checkpoints")
    ensure_dir(out_dir / "test_time_iterative")

    obs_dataset = ObservationDataset(
        num_samples=cfg.num_observations,
        image_size=cfg.image_size,
        line_width=cfg.line_width,
        min_radius=cfg.min_radius,
        max_radius=cfg.max_radius,
        margin=cfg.margin,
        seed=cfg.seed,
    )
    
    
    test_dataset = ObservationDataset(
        num_samples=100,
        image_size=cfg.image_size,
        line_width=cfg.line_width,
        min_radius=cfg.min_radius,
        max_radius=cfg.max_radius,
        margin=cfg.margin,
        seed=cfg.seed + 999,   # 不同 seed，保证 unseen
    )
    
    
    obs_loader = DataLoader(obs_dataset, batch_size=128, shuffle=False)

    model = CircleInferenceNet(image_size=cfg.image_size).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    buffer = HistoricalBuffer()

    train_losses = []
    param_mse_curve = []
    image_mse_curve = []
    edge_iou_curve = []
    edge_f1_curve = []

    for it in range(1, cfg.iterations + 1):
        # Sampling step
        all_new_samples = []
        for obs_imgs, _ in obs_loader:
            new_samples = sampling_step(model, obs_imgs, cfg, device)
            all_new_samples.extend(new_samples)

        buffer.update(all_new_samples, keep_ratio=cfg.hist_keep_ratio)

        train_dataset = buffer.get_dataset()
        train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)

        # Training step
        train_loss = train_one_iteration(model, train_loader, optimizer, device, cfg)

        # Evaluation
        metrics, example = evaluate_dataset(model, obs_dataset, cfg, device)

        train_losses.append(train_loss)
        param_mse_curve.append(metrics["param_mse"])
        image_mse_curve.append(metrics["image_mse"])
        edge_iou_curve.append(metrics["edge_iou"])
        edge_f1_curve.append(metrics["edge_f1"])

        print(
            f"[Iteration {it:03d}] "
            f"train_loss={train_loss:.6f} | "
            f"param_mse={metrics['param_mse']:.6f} | "
            f"image_mse={metrics['image_mse']:.6f} | "
            f"edge_iou={metrics['edge_iou']:.4f} | "
            f"edge_f1={metrics['edge_f1']:.4f}"
        )

        if it % cfg.save_every == 0 or it == 1 or it == cfg.iterations:
            real_img, syn_img, pred_params, gt_params = example

            save_comparison(
                real_img=real_img,
                syn_img=syn_img,
                pred_params=pred_params,
                gt_params=gt_params,
                save_path=out_dir / "comparisons" / f"iter_{it:03d}.png",
                title=f"Iteration {it}",
            )

            torch.save(
                model.state_dict(),
                out_dir / "checkpoints" / f"model_iter_{it:03d}.pt",
            )

    save_curve(train_losses, "Training Loss", out_dir / "training_loss_curve.png")
    save_curve(param_mse_curve, "Param MSE", out_dir / "param_mse_curve.png")
    save_curve(image_mse_curve, "Image MSE", out_dir / "image_mse_curve.png")
    save_curve(edge_iou_curve, "Edge IoU", out_dir / "edge_iou_curve.png")
    save_curve(edge_f1_curve, "Edge F1", out_dir / "edge_f1_curve.png")

    save_json(
        {
            "train_loss_per_iteration": train_losses,
            "param_mse_per_iteration": param_mse_curve,
            "image_mse_per_iteration": image_mse_curve,
            "edge_iou_per_iteration": edge_iou_curve,
            "edge_f1_per_iteration": edge_f1_curve,
            "num_observations": cfg.num_observations,
        },
        out_dir / "metrics.json",
    )

    # ------------------------------------------------------
    # 测试时迭代推理：对一张新图 x_new 继续“转圈”
    # ------------------------------------------------------
    test_x, test_gt = test_dataset[0]

    final_params, final_syn, test_history, _ = solve_single_image_iteratively(
        model=model,
        x_new=test_x,
        cfg=cfg,
        device=device,
        gt_params=test_gt,
    )

    # ------------------------------------------------------
    # direct inference：先看训练好的模型直接预测这张 unseen 图的效果
    # ------------------------------------------------------
    model.eval()
    with torch.no_grad():
        direct_pred = model(test_x.unsqueeze(0).to(device))
        direct_pred = clamp_params(
            direct_pred,
            image_size=cfg.image_size,
            margin=cfg.margin,
        )
        direct_syn = draw_circle_batch(
            direct_pred,
            image_size=cfg.image_size,
            line_width=cfg.line_width,
        ).cpu()

    save_comparison(
        real_img=test_x.unsqueeze(0),
        syn_img=direct_syn,
        pred_params=direct_pred[0].cpu(),
        gt_params=test_gt,
        save_path=out_dir / "test_time_iterative" / "test_direct_result.png",
        title="Direct Inference Before Iteration",
    )    

    save_comparison(
        real_img=test_x.unsqueeze(0),
        syn_img=final_syn,
        pred_params=final_params,
        gt_params=test_gt,
        save_path=out_dir / "test_time_iterative" / "test_iterative_result.png",
        title="Test-time Iterative Inference",
    )

    save_json(
        test_history,
        out_dir / "test_time_iterative" / "test_iterative_history.json",
    )

    print("Done. Outputs saved to:", out_dir.resolve())


if __name__ == "__main__":
    main()