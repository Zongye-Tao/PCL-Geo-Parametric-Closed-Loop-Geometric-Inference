# run_outer_inner_visualize.py
import torch
import torch.nn.functional as F

from config import Config
from model import CircleInferenceNet
from iterative_inference import solve_single_image_iteratively

from outer_dataset import OuterDataset
from outer_inference import OuterLoop
from outer_inner_bridge import patch_params_to_global
from vis_utils import visualize_full_pipeline


def get_device(device_str="cuda"):
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_test_cfg():
    cfg = Config()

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

    cfg.image_size = 128
    return cfg


def run_inner_on_patch(patch, device):
    cfg = build_test_cfg()
    model = CircleInferenceNet(image_size=cfg.image_size).to(device)

    final_params, final_syn_img, history, local_model = solve_single_image_iteratively(
        model=model,
        x_new=patch,
        cfg=cfg,
        device=device,
        gt_params=None,
    )
    return final_params, final_syn_img, history, local_model


def main():
    device = get_device("cuda")

    # 用新seed作为测试集
    dataset = OuterDataset(num_samples=16, img_size=192, seed=999)

    # 你可以改这里的样本编号
    sample_idx = 0

    img_small, heat_gt, scale_gt, img_big = dataset[sample_idx]

    # 准备 batch 维度
    img_big_b = img_big.unsqueeze(0).to(device)      # [1,1,192,192]
    img_small_b = img_small.unsqueeze(0).to(device)  # [1,1,128,128]

    # 1) 外环
    outer = OuterLoop("outer.pth", device=device)
    patch, (crop_cx, crop_cy, crop_size) = outer.run(img_big_b)

    print(f"[outer] crop center=({crop_cx:.2f}, {crop_cy:.2f}), crop_size={crop_size:.2f}")
    print(f"[outer] patch shape={patch.shape}")

    # 2) 内环
    pred_local, final_syn_img, history, local_model = run_inner_on_patch(patch, device=device)
    print(f"[inner-local] pred_patch={pred_local}")

    # 3) 回写到原图
    pred_global = patch_params_to_global(
        pred_local,
        crop_center_x=crop_cx,
        crop_center_y=crop_cy,
        crop_size=crop_size,
        patch_size=128
    )
    print(f"[global] pred_global={pred_global}")

    # 4) 可视化
    save_path = f"outer_inner_vis_{sample_idx}.png"
    visualize_full_pipeline(
        img_big=img_big_b,
        img_small=img_small_b,
        crop_cx=crop_cx,
        crop_cy=crop_cy,
        crop_size=crop_size,
        patch=patch,
        inner_syn_img=final_syn_img,
        pred_global=pred_global,
        save_path=save_path,
        title_prefix=f"Sample {sample_idx} - "
    )
    print(f"saved visualization to {save_path}")

    # 5) 再额外保存一张 only-big-image 的预测图（可选展示）
    # 这里不额外写新函数了，完整图已经包含在 outer_inner_vis 里


if __name__ == "__main__":
    main()