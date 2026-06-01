from copy import deepcopy
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import HistoricalBuffer
from renderer import clamp_params, draw_circle_batch
from metrics import image_mse, edge_iou, edge_f1


@torch.no_grad()
def compute_consistency(model, x_obs, cfg, device):
    """
    计算参数空间一致性：

        z1 = R(x_real)
        x1 = F(z1)
        z2 = R(x1)

    返回：
    - z1: 第一次从真实图拆出来的参数
    - x1: 用 z1 重建得到的图
    - z2: 把 x1 再送回同一个反模型得到的参数
    - consistency_delta = mean(|z2 - z1|)
    """
    model.eval()

    x_obs = x_obs.to(device)

    # 第一次拆参数
    z1 = model(x_obs)
    z1 = clamp_params(z1, image_size=cfg.image_size, margin=cfg.margin)

    # 用 z1 生成图
    x1 = draw_circle_batch(
        z1,
        image_size=cfg.image_size,
        line_width=cfg.line_width,
    )

    # 再拆一次参数
    z2 = model(x1)
    z2 = clamp_params(z2, image_size=cfg.image_size, margin=cfg.margin)

    consistency_delta = torch.mean(torch.abs(z2 - z1)).item()

    return (
        z1.detach().cpu(),
        x1.detach().cpu(),
        z2.detach().cpu(),
        float(consistency_delta),
    )

@torch.no_grad()
def rank_synthetic_candidates(new_samples, x_obs, topk: int):
    """
    对 synthetic candidates 按“更像当前观测图”进行排序，只保留 top-k。
    排序分数越小越好：
        score = image_mse(x_obs, x_syn) - 0.05 * edge_iou(x_obs, x_syn)

    注意：
    - 这里完全不使用 gt
    - 只使用当前观测图 x_obs 做无监督筛选
    """
    ranked = []

    x_obs_cpu = x_obs.detach().cpu()
    if x_obs_cpu.dim() == 4:
        x_obs_cpu = x_obs_cpu[0:1]
    elif x_obs_cpu.dim() == 3:
        x_obs_cpu = x_obs_cpu.unsqueeze(0)

    for x_syn, z in new_samples:
        x_syn_b = x_syn.unsqueeze(0) if x_syn.dim() == 3 else x_syn
        curr_mse = float(image_mse(x_obs_cpu, x_syn_b))
        curr_iou = float(edge_iou(x_obs_cpu, x_syn_b))
        score = curr_mse - 0.05 * curr_iou
        ranked.append((score, curr_mse, curr_iou, (x_syn, z)))

    ranked.sort(key=lambda t: t[0])
    kept = [item[-1] for item in ranked[:topk]]
    return kept, ranked

@torch.no_grad()
def build_guided_output(base_pred, ranked_candidates, cfg):
    """
    方法3：
    协同2不改训练集，只在本轮内部构造 guided output。

    输入:
    - base_pred: [3]，即本轮 z_base = R_t(X_obs)
    - ranked_candidates: rank_synthetic_candidates 返回的排序结果

    输出:
    - z_guide: 由 top-m candidate 加权得到的引导中心
    - z_out:   与 base_pred 融合后的本轮输出
    """
    if (not cfg.test_use_c2_guidance) or len(ranked_candidates) == 0:
        z_guide = base_pred.clone()
        z_out = base_pred.clone()
        return z_guide, z_out

    topm = min(cfg.test_c2_topm, len(ranked_candidates))
    top_items = ranked_candidates[:topm]

    # ranked_candidates 当前格式是:
    # (score, curr_mse, curr_iou, (x_syn, z))
    scores = torch.tensor(
        [float(item[0]) for item in top_items],
        dtype=torch.float32,
    )

    # 分数越小越好，所以前面加负号
    score_min = scores.min()
    weights = torch.softmax(-cfg.test_c2_tau * (scores - score_min), dim=0)

    zs = torch.stack(
        [item[3][1].float() for item in top_items],
        dim=0,   # [m, 3]
    )

    z_guide = (weights.unsqueeze(1) * zs).sum(dim=0)

    beta = cfg.test_c2_beta
    z_out = (1.0 - beta) * base_pred.float() + beta * z_guide.float()

    return z_guide, z_out



def train_one_test_iteration(model, loader, optimizer, device, epochs: int):
    """
    测试时，对局部模型做若干个 epoch 的小训练。
    """
    model.train()
    criterion = nn.MSELoss()

    epoch_losses = []
    for _ in range(epochs):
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

        if len(batch_losses) > 0:
            epoch_losses.append(sum(batch_losses) / len(batch_losses))

    if len(epoch_losses) == 0:
        return 0.0

    return sum(epoch_losses) / len(epoch_losses)


@torch.no_grad()
def sampling_step_single(model, x_obs, cfg, device, test_it: int):
    """
    针对单张新图 x_new 做 sampling：
    1. 先用当前反模型得到 base prediction
    2. 再围绕这个中心做多个采样
    3. 通过正模型生成 synthetic pairs
    """
    model.eval()

    x_obs = x_obs.to(device)  # [1, 1, H, W]
    base_pred = model(x_obs)
    base_pred = clamp_params(base_pred, image_size=cfg.image_size, margin=cfg.margin)

    new_samples = []

    curr_sigma_cx_local = cfg.test_sigma_cx_local
    curr_sigma_cy_local = cfg.test_sigma_cy_local
    curr_sigma_r_local = cfg.test_sigma_r_local
    curr_global_ratio = cfg.test_global_explore_ratio

    if cfg.test_adaptive_sampling and test_it > cfg.test_adaptive_after_iter:
        decay_steps = test_it - cfg.test_adaptive_after_iter
        local_decay = cfg.test_adaptive_sigma_decay ** decay_steps
        global_decay = cfg.test_adaptive_global_decay ** decay_steps

        curr_sigma_cx_local = max(0.5, cfg.test_sigma_cx_local * local_decay)
        curr_sigma_cy_local = max(0.5, cfg.test_sigma_cy_local * local_decay)
        curr_sigma_r_local = max(0.3, cfg.test_sigma_r_local * local_decay)

        curr_global_ratio = max(
            cfg.test_adaptive_min_global_ratio,
            cfg.test_global_explore_ratio * global_decay,
        )

    for _ in range(cfg.samples_per_observation):
        use_global = torch.rand(1).item() < curr_global_ratio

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
                    torch.randn(1, device=device).item() * curr_sigma_cx_local,
                    torch.randn(1, device=device).item() * curr_sigma_cy_local,
                    torch.randn(1, device=device).item() * curr_sigma_r_local,
                ]],
                dtype=torch.float32,
                device=device,
            )

        z = base_pred + eps
        z = clamp_params(z, image_size=cfg.image_size, margin=cfg.margin)

        x_syn = draw_circle_batch(
            z,
            image_size=cfg.image_size,
            line_width=cfg.line_width,
        )

        new_samples.append((x_syn.squeeze(0).cpu(), z.squeeze(0).cpu()))

    return (
        new_samples,
        base_pred.squeeze(0).detach().cpu(),
        {
            "curr_sigma_cx_local": float(curr_sigma_cx_local),
            "curr_sigma_cy_local": float(curr_sigma_cy_local),
            "curr_sigma_r_local": float(curr_sigma_r_local),
            "curr_global_ratio": float(curr_global_ratio),
        },
    )


@torch.no_grad()
def predict_and_render(model, x_obs, cfg, device):
    """
    用当前模型对 x_obs 做一次预测，并画出重建图。
    """
    model.eval()

    x_obs = x_obs.to(device)
    pred_params = model(x_obs)
    pred_params = clamp_params(pred_params, image_size=cfg.image_size, margin=cfg.margin)

    syn_img = draw_circle_batch(
        pred_params,
        image_size=cfg.image_size,
        line_width=cfg.line_width,
    )

    return pred_params.detach().cpu(), syn_img.detach().cpu()


def solve_single_image_iteratively(model, x_new, cfg, device, gt_params=None):
    """
    对一个新的 observation 图 x_new 执行 test-time iterative inference。

    这里的 test 阶段不是一次性前向推理，而是继续沿用训练阶段的闭环思路：
    1. 用当前模型对 x_new 得到参数中心
    2. 围绕这个中心 sampling
    3. 生成 synthetic pairs
    4. 用这些训练对继续训练局部模型
    5. 每轮计算参数空间闭环一致性：
           z1 = R(x_real)
           z2 = R(F(z1))
       当 z1 和 z2 足够接近时停止

    返回：
    - final_params
    - final_syn_img
    - history
    - local_model
    """
    local_model = deepcopy(model).to(device)

    optimizer = torch.optim.Adam(
        local_model.parameters(),
        lr=cfg.test_lr,
        weight_decay=cfg.weight_decay,
    )

    local_buffer = HistoricalBuffer()

    # 保证 x_new 是 [1, 1, H, W]
    x_new = x_new.unsqueeze(0) if x_new.dim() == 3 else x_new

    # gt_params 只处理一次
    if gt_params is not None:
        gt_params = gt_params.detach().cpu()

    history = []

    
    
    best_score = float("inf")
    best_state_dict = None
    best_pred_params = None
    best_syn_img = None
    best_iter = -1

    best_image_mse_so_far = float("inf")
    no_improve_count = 0
    
    
    for test_it in range(1, cfg.test_iterations + 1):
        # 1) 对这张新图重新采样，生成新的 synthetic pairs
        new_samples, base_pred, sampling_info = sampling_step_single(
            local_model, x_new, cfg, device, test_it
        )

        # 2) 先对 synthetic candidates 做筛选，再更新局部 buffer
        if cfg.test_use_candidate_filter and test_it > 25:
            filtered_samples, ranked_candidates = rank_synthetic_candidates(
                new_samples=new_samples,
                x_obs=x_new,
                topk=min(cfg.test_candidate_keep_topk, len(new_samples)),
            )
        else:
            filtered_samples = new_samples
            ranked_candidates = []

        local_buffer.update(filtered_samples, keep_ratio=cfg.test_hist_keep_ratio)

        # 3) 用这些训练对继续训练“同一个反模型”的局部副本
        train_dataset = local_buffer.get_dataset()
        train_loader = DataLoader(
            train_dataset,
            batch_size=min(cfg.test_batch_size, max(len(train_dataset), 1)),
            shuffle=True,
        )

        train_loss = train_one_test_iteration(
            local_model,
            train_loader,
            optimizer,
            device,
            epochs=cfg.test_epochs_per_iteration,
        )

        # 4) 用更新后的局部模型，对 x_new 做一次预测
        pred_params, syn_img = predict_and_render(local_model, x_new, cfg, device)

        # 当前反模型输出，视作本轮 base output
        pred_params_1d = pred_params[0].float()

        # --------------------------------------------------
        # 方法3：协同2只做“本轮输出引导”
        # 不改外层主干，不改下一轮必须重新从目标图像出发
        # --------------------------------------------------
        if len(ranked_candidates) > 0 and cfg.test_use_c2_guidance:
            z_guide, z_out = build_guided_output(
                base_pred=pred_params_1d,
                ranked_candidates=ranked_candidates,
                cfg=cfg,
            )

            z_out_batched = z_out.unsqueeze(0)
            z_out_batched = clamp_params(
                z_out_batched,
                image_size=cfg.image_size,
                margin=cfg.margin,
            )

            syn_img = draw_circle_batch(
                z_out_batched,
                image_size=cfg.image_size,
                line_width=cfg.line_width,
            ).cpu()

            pred_params_1d = z_out_batched[0].detach().cpu()
            syn_img_1 = syn_img[0:1]
        else:
            z_guide = pred_params_1d.clone()
            z_out = pred_params_1d.clone()
            syn_img_1 = syn_img[0:1]

        x_obs_1 = x_new.detach().cpu()
        
        

        # 5) 计算参数空间一致性：
        #    z1 = R(x_real), x1 = F(z1), z2 = R(x1)
        z1_cons, _, z2_cons, consistency_delta = compute_consistency(
            local_model,
            x_new,
            cfg,
            device,
        )

        z1_cons_1d = z1_cons[0]
        z2_cons_1d = z2_cons[0]

        
        curr_image_mse = float(image_mse(x_obs_1, syn_img_1))
        curr_edge_iou = float(edge_iou(x_obs_1, syn_img_1))
        curr_edge_f1 = float(edge_f1(x_obs_1, syn_img_1))
        curr_combined_score = curr_image_mse - cfg.test_edge_iou_weight * curr_edge_iou
        
        # 6) 记录指标
        record = {
            "test_iteration": test_it,
            "train_loss": float(train_loss),

            "buffer_size": int(len(train_dataset)),
            "num_new_samples": int(len(new_samples)),
            "num_filtered_samples": int(len(filtered_samples)),

            "base_pred_cx": float(base_pred[0].item()),
            "base_pred_cy": float(base_pred[1].item()),
            "base_pred_r": float(base_pred[2].item()),

            "pred_cx": float(pred_params_1d[0].item()),
            "pred_cy": float(pred_params_1d[1].item()),
            "pred_r": float(pred_params_1d[2].item()),

            "image_mse": curr_image_mse,
            "edge_iou": curr_edge_iou,
            "edge_f1": curr_edge_f1,
            "combined_score": float(curr_combined_score),

            "consistency_z1_cx": float(z1_cons_1d[0].item()),
            "consistency_z1_cy": float(z1_cons_1d[1].item()),
            "consistency_z1_r": float(z1_cons_1d[2].item()),
            "consistency_z2_cx": float(z2_cons_1d[0].item()),
            "consistency_z2_cy": float(z2_cons_1d[1].item()),
            "consistency_z2_r": float(z2_cons_1d[2].item()),
            "consistency_delta": float(consistency_delta),

            "curr_sigma_cx_local": sampling_info["curr_sigma_cx_local"],
            "curr_sigma_cy_local": sampling_info["curr_sigma_cy_local"],
            "curr_sigma_r_local": sampling_info["curr_sigma_r_local"],
            "curr_global_ratio": sampling_info["curr_global_ratio"],
            "c2_guidance_used": bool(cfg.test_use_c2_guidance and len(ranked_candidates) > 0),
            "c2_beta": float(cfg.test_c2_beta),
        }

        
        

        if len(ranked_candidates) > 0 and cfg.test_use_c2_guidance:
            record["guide_cx"] = float(z_guide[0].item())
            record["guide_cy"] = float(z_guide[1].item())
            record["guide_r"] = float(z_guide[2].item())

            record["guided_out_cx"] = float(z_out[0].item())
            record["guided_out_cy"] = float(z_out[1].item())
            record["guided_out_r"] = float(z_out[2].item())   
        
        
        

        if gt_params is not None:
            record["param_mse"] = float(((pred_params_1d - gt_params) ** 2).mean().item())

        history.append(record)

        # 7) 保存 best model（不依赖 gt）
        if cfg.test_best_metric == "image_mse":
            candidate_score = curr_image_mse
        elif cfg.test_best_metric == "edge_iou":
            candidate_score = -curr_edge_iou
        else:
            candidate_score = curr_combined_score

        if cfg.test_use_best_model and candidate_score < best_score:
            best_score = candidate_score
            best_state_dict = deepcopy(local_model.state_dict())
            best_pred_params = pred_params_1d.detach().cpu().clone()
            best_syn_img = syn_img_1.detach().cpu().clone()
            best_iter = test_it

        # 8) 记录“观测拟合是否还在改善”
        if curr_image_mse < best_image_mse_so_far - cfg.test_stop_min_improvement:
            best_image_mse_so_far = curr_image_mse
            no_improve_count = 0
        else:
            no_improve_count += 1

        # 9) 新的 stop：必须同时满足
        #    - 已到最小迭代数
        #    - consistency 足够小
        #    - 图像拟合近期没有继续改善
        if (
            test_it >= cfg.test_min_iterations
            and consistency_delta < cfg.test_consistency_tol
            and no_improve_count >= cfg.test_stop_patience
        ):
            break

    if cfg.test_use_best_model and best_state_dict is not None:
        local_model.load_state_dict(best_state_dict)
        final_params = best_pred_params
        final_syn_img = best_syn_img
    else:
        pred_params, syn_img = predict_and_render(local_model, x_new, cfg, device)
        final_params = pred_params[0]
        final_syn_img = syn_img[0:1]

    if len(history) > 0:
        history[-1]["selected_best_iter"] = int(best_iter)
        history[-1]["selected_best_score"] = float(best_score)

    return final_params, final_syn_img, history, local_model