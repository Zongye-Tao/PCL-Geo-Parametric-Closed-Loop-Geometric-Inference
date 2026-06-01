from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    image_size: int = 128
    line_width: int = 2

    # 多张 observation 数据
    num_observations: int = 1000

    # 圆参数范围（确保圆完整在图里）
    min_radius: float = 8.0
    max_radius: float = 36.0
    margin: float = 4.0

    # EmJEm 训练参数
    iterations: int = 60
    epochs_per_iteration: int = 10
    batch_size: int = 64

    # 每轮对每张 observation 采样多少个 latent
    samples_per_observation: int = 2

    # 历史训练对保留比例
    hist_keep_ratio: float = 0.67

    # posterior 附近采样噪声
    sigma_cx_local: float = 2.5
    sigma_cy_local: float = 2.5
    sigma_r_local: float = 1.8

    # 更宽探索采样噪声
    sigma_cx_global: float = 10.0
    sigma_cy_global: float = 10.0
    sigma_r_global: float = 6.0

    # 每个 observation 里，有多少比例使用宽探索采样
    global_explore_ratio: float = 0.35

    lr: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 42
    device: str = "cuda"

    output_dir: str = "outputs_dataset"
    save_every: int = 5

    # --------------------------------------------------
    # Test-time iterative inference
    # --------------------------------------------------

    test_iterations: int = 20
    test_epochs_per_iteration: int = 3
    test_batch_size: int = 16
    test_hist_keep_ratio: float = 0.67
    test_min_iterations: int = 3
    test_consistency_tol: float = 0.15

    test_sigma_cx_local: float = 0.8
    test_sigma_cy_local: float = 0.8
    test_sigma_r_local: float = 0.5
    test_global_explore_ratio: float = 0.0

    # --------------------------------------------------
    # 新增：candidate filtering
    # --------------------------------------------------

    test_candidate_keep_topk: int = 8
    test_use_candidate_filter: bool = True

    # --------------------------------------------------
    # 新增：stop 控制
    # --------------------------------------------------

    test_stop_patience: int = 8
    test_stop_min_improvement: float = 1e-4

    # --------------------------------------------------
    # 新增：best model 选择
    # --------------------------------------------------

    test_use_best_model: bool = True
    test_best_metric: str = "combined"

    test_edge_iou_weight: float = 0.05

    # --------------------------------------------------
    # 新增：自适应采样
    # --------------------------------------------------

    test_adaptive_sampling: bool = True
    test_adaptive_after_iter: int = 15
    test_adaptive_sigma_decay: float = 0.95
    test_adaptive_global_decay: float = 0.90
    test_adaptive_min_global_ratio: float = 0.05

    # --------------------------------------------------
    # Method-3: 协同2只做本轮输出引导
    # --------------------------------------------------
    test_use_c2_guidance: bool = True

    # 当前轮输出 = (1-beta) * z_base + beta * z_guide
    test_c2_beta: float = 0.20

    # 用前多少个 candidate 构造 z_guide
    test_c2_topm: int = 3

    # softmax 温度，越大越偏向第一名
    test_c2_tau: float = 12.0
    
    # test-time learning rate
    test_lr: float = 1e-4

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)