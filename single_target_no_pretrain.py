from pathlib import Path

import torch

from config import Config
from dataset import ObservationDataset
from iterative_inference import solve_single_image_iteratively
from model import CircleInferenceNet
from renderer import clamp_params, draw_circle_batch
from utils import ensure_dir, save_comparison, save_json, set_seed
from metrics import image_mse, edge_iou, edge_f1


def get_device(device_str: str) -> torch.device:
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def add_gaussian_noise(img: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return img.clone()
    noise = torch.randn_like(img) * sigma
    return (img + noise).clamp(0.0, 1.0)


@torch.no_grad()
def run_direct_once(model, x_img, cfg, device):
    """
    不做任何预训练，只用当前随机初始化模型 direct forward 一次。
    注意：这里绝不使用 gt_params。
    """
    model.eval()
    x = x_img.unsqueeze(0).to(device) if x_img.dim() == 3 else x_img.to(device)

    pred = model(x)
    pred = clamp_params(pred, image_size=cfg.image_size, margin=cfg.margin)

    syn = draw_circle_batch(
        pred,
        image_size=cfg.image_size,
        line_width=cfg.line_width,
    ).cpu()

    return pred[0].detach().cpu(), syn


@torch.no_grad()
def save_iteration_visuals(history, x_img, gt_params, save_dir: Path):
    """
    这里只保存 history json，不逐轮重建。
    如果你后面想看每一轮图像，我可以再给你补。
    """
    ensure_dir(save_dir)
    save_json(history, save_dir / "iterative_history.json")


def main():
    cfg = Config()
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    # =========================================================
    # 单图无预训练时的 test-time iterative 参数
    # =========================================================
    cfg.test_iterations = 80
    cfg.test_epochs_per_iteration = 8
    cfg.test_batch_size = 16
    cfg.test_hist_keep_ratio = 0.9
    cfg.test_min_iterations = 20
    cfg.test_consistency_tol = 0.03

    cfg.samples_per_observation = 32

    cfg.test_sigma_cx_local = 3.0
    cfg.test_sigma_cy_local = 3.0
    cfg.test_sigma_r_local = 2.0
    cfg.test_global_explore_ratio = 0.5

    cfg.test_candidate_keep_topk = 16
    cfg.test_use_candidate_filter = False

    cfg.test_stop_patience = 12
    cfg.test_stop_min_improvement = 1e-4

    cfg.test_use_best_model = True
    cfg.test_best_metric = "edge_iou"
    cfg.test_edge_iou_weight = 0.20

    cfg.test_adaptive_sampling = True
    cfg.test_adaptive_after_iter = 35
    cfg.test_adaptive_sigma_decay = 0.98
    cfg.test_adaptive_global_decay = 0.97
    cfg.test_adaptive_min_global_ratio = 0.20
    
    cfg.test_use_c2_guidance = True
    cfg.test_c2_beta = 0.20
    cfg.test_c2_topm = 3
    cfg.test_c2_tau = 12.0
    cfg.test_lr = 1e-3
    
    out_dir = Path("outputs_single_target_no_pretrain")
    ensure_dir(out_dir)

    # =========================================================
    # 1) 造一张唯一目标图
    #
    # 注意：
    # gt_params 只是“我们自己知道”，用于最终评估和可视化标题。
    # 算法内部绝不允许把 gt_params 当监督信号参与训练。
    # =========================================================
    one_sample_dataset = ObservationDataset(
        num_samples=1,
        image_size=cfg.image_size,
        line_width=cfg.line_width,
        min_radius=cfg.min_radius,
        max_radius=cfg.max_radius,
        margin=cfg.margin,
        seed=cfg.seed + 2026,
    )

    clean_img, gt_params = one_sample_dataset[0]

    # 保存干净目标图（这里只是显示，pred/gt 都填 gt，为了图能正常保存）
    save_comparison(
        real_img=clean_img.unsqueeze(0),
        syn_img=clean_img.unsqueeze(0),
        pred_params=gt_params,
        gt_params=gt_params,
        save_path=out_dir / "target_clean.png",
        title="Clean target image (GT hidden from algorithm)",
    )

    # =========================================================
    # 2) 不同噪声版本
    # =========================================================
    noise_sigmas = [0.0, 0.02, 0.05, 0.10]

    summary = []

    for sigma in noise_sigmas:
        sigma_name = f"sigma_{sigma:.3f}"
        sigma_dir = out_dir / sigma_name
        ensure_dir(sigma_dir)

        # 构造当前噪声版本目标图
        target_img = add_gaussian_noise(clean_img, sigma=sigma)

        # 保存 noisy target
        save_comparison(
            real_img=target_img.unsqueeze(0),
            syn_img=target_img.unsqueeze(0),
            pred_params=gt_params,
            gt_params=gt_params,
            save_path=sigma_dir / "target_input.png",
            title=f"Target input | sigma={sigma:.3f} | GT hidden from algorithm",
        )

        # =====================================================
        # 3) 随机初始化一个反模型（不加载任何 checkpoint）
        # =====================================================
        model = CircleInferenceNet(image_size=cfg.image_size).to(device)

        # =====================================================
        # 4) direct：随机模型直接 forward 一次
        #    这里只是为了对比起点有多差，不使用 gt 参与算法。
        # =====================================================
        direct_params, direct_syn = run_direct_once(model, target_img, cfg, device)

        save_comparison(
            real_img=target_img.unsqueeze(0),
            syn_img=direct_syn,
            pred_params=direct_params,
            gt_params=gt_params,
            save_path=sigma_dir / "direct_before_iterative.png",
            title=f"Direct before iterative | sigma={sigma:.3f}",
        )

        direct_metrics = {
            "param_mse_for_evaluation_only": float(((direct_params - gt_params) ** 2).mean().item()),
            "image_mse": float(image_mse(target_img.unsqueeze(0), direct_syn)),
            "edge_iou": float(edge_iou(target_img.unsqueeze(0), direct_syn)),
            "edge_f1": float(edge_f1(target_img.unsqueeze(0), direct_syn)),
        }

        # =====================================================
        # 5) 不预训练，直接在这一张图上开始 iterative learning
        #
        # 注意：
        # 传 gt_params 只是为了 history 里记录 param_mse 方便我们评估。
        # 它不进入训练 loss，不参与 sampling，不参与优化。
        # =====================================================
        final_params, final_syn, history, _ = solve_single_image_iteratively(
            model=model,
            x_new=target_img,
            cfg=cfg,
            device=device,
            gt_params=gt_params,
        )

        save_comparison(
            real_img=target_img.unsqueeze(0),
            syn_img=final_syn,
            pred_params=final_params,
            gt_params=gt_params,
            save_path=sigma_dir / "iterative_final.png",
            title=f"Iterative final | sigma={sigma:.3f} | iters={len(history)}",
        )

        iterative_metrics = {
            "param_mse_for_evaluation_only": float(((final_params - gt_params) ** 2).mean().item()),
            "image_mse": float(image_mse(target_img.unsqueeze(0), final_syn)),
            "edge_iou": float(edge_iou(target_img.unsqueeze(0), final_syn)),
            "edge_f1": float(edge_f1(target_img.unsqueeze(0), final_syn)),
            "num_iterations": len(history),
        }

        save_iteration_visuals(
            history=history,
            x_img=target_img,
            gt_params=gt_params,
            save_dir=sigma_dir,
        )

        summary.append(
            {
                "sigma": sigma,
                "gt_params_for_evaluation_only": {
                    "cx": float(gt_params[0].item()),
                    "cy": float(gt_params[1].item()),
                    "r": float(gt_params[2].item()),
                },
                "direct_metrics": direct_metrics,
                "iterative_metrics": iterative_metrics,
                "direct_pred": {
                    "cx": float(direct_params[0].item()),
                    "cy": float(direct_params[1].item()),
                    "r": float(direct_params[2].item()),
                },
                "iterative_pred": {
                    "cx": float(final_params[0].item()),
                    "cy": float(final_params[1].item()),
                    "r": float(final_params[2].item()),
                },
            }
        )

        print("=" * 80)
        print(f"[{sigma_name}]")
        print(
            f"Direct    | param_mse(eval only)={direct_metrics['param_mse_for_evaluation_only']:.6f} | "
            f"image_mse={direct_metrics['image_mse']:.6f} | "
            f"edge_iou={direct_metrics['edge_iou']:.4f} | "
            f"edge_f1={direct_metrics['edge_f1']:.4f}"
        )
        print(
            f"Iterative | param_mse(eval only)={iterative_metrics['param_mse_for_evaluation_only']:.6f} | "
            f"image_mse={iterative_metrics['image_mse']:.6f} | "
            f"edge_iou={iterative_metrics['edge_iou']:.4f} | "
            f"edge_f1={iterative_metrics['edge_f1']:.4f} | "
            f"iters={iterative_metrics['num_iterations']}"
        )

    save_json(summary, out_dir / "summary.json")
    print("=" * 80)
    print("Done. Results saved to:", out_dir.resolve())


if __name__ == "__main__":
    main()