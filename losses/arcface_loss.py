import torch
import torch.nn.functional as F
import wandb

def arcface_loss(outputs, targets, margin=0.5, s=30):
    """
    修正后的 ArcFace Loss，用于 Model Inversion
    核心改动：Loss = -cos(theta + m)
    """
    wandb.run.summary['margin'] = margin
    wandb.run.summary['s'] = s
    # 1. 归一化 + 计算 Cosine (与你原代码一致)
    u = F.normalize(outputs, p=2, dim=1)
    
    # 获取目标类别的向量中心 (如果是分类层权重，则是 weights[target])
    # 如果 targets 是 one-hot 或 identity vector，这里逻辑是对的
    v = torch.eye(outputs.shape[-1], device=outputs.device)[targets] 
    
    cos_theta = torch.sum(u * v, dim=1)
    
    # 2. 反算角度 theta (保持数值稳定)
    eps = 1e-7
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos_theta)
    
    # 3. 【关键】在角度上加 Margin，然后重新求 Cosine
    # 逻辑：我们要最大化 cos(theta + m)，也就是最小化 -cos(theta + m)
    final_target_theta = theta + margin
    
    # 防止角度超过 PI (虽然在攻击后期不太可能，但为了安全)
    final_target_theta = torch.clamp(final_target_theta, 0, 3.14159)
    
    # 4. 计算 Loss
    # 为什么要变回 Cosine？
    # 因为 d(-cos(x))/dx = sin(x)。
    # 当 theta 趋近于 0 时，普通的 cos(theta) 梯度 sin(0)=0 (消失)。
    # 但加上 margin 后，梯度变成 sin(0 + m) = sin(0.3) ≈ 0.3 (保持推力！)
    loss = -1.0 * torch.cos(final_target_theta)
    
    # 可选：乘上 scale s (ArcFace 原文中 s=64)，这相当于放大梯度 Learning Rate
    return (loss * s).mean()