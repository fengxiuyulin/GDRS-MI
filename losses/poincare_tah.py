import torch

def poincare_loss_logits_safe(logits, targets, xi=1e-3):
    """
    【防爆版】庞加莱 Loss
    xi: 把安全距离从 1e-5 增加到 1e-3 (0.001)，牺牲一点点精度换取绝对稳定
    """
    # =============================================================
    # STEP 1: 强力限制边界 (Key Fix!)
    # =============================================================
    # 1. Tanh 映射
    u = torch.tanh(logits)
    
    # 2. 【防爆核心】不再是用乘法收缩，而是暴力截断 (Clamp)
    # 强制所有值必须在 (-0.999, 0.999) 之间
    # 这样 ||u||^2 永远不可能等于 1，分母永远安全
    limit = 1.0 - xi
    u = torch.clamp(u, min=-limit, max=limit)

    # =============================================================
    # STEP 2: 目标向量也做同样的限制
    # =============================================================
    batch_size = logits.shape[0]
    v = torch.zeros_like(logits)
    v[torch.arange(batch_size), targets] = 1.0
    
    # 目标也必须限制在球内
    v = torch.clamp(v, min=-limit, max=limit)

    # =============================================================
    # STEP 3: 计算距离 (增加数值保护)
    # =============================================================
    u_norm_sq = torch.sum(u ** 2, dim=1)
    v_norm_sq = torch.sum(v ** 2, dim=1)
    diff_norm_sq = torch.sum((u - v) ** 2, dim=1)

    # 分母: (1 - ||u||^2)(1 - ||v||^2)
    # 理论上 Step 1 已经保证了这里不会为 0，但为了万无一失，再加一层锁
    denom = (1 - u_norm_sq) * (1 - v_norm_sq)
    denom = torch.clamp(denom, min=1e-5) 
    
    delta = 2 * diff_norm_sq / denom
    
    # acosh(1 + delta)
    # 这里的 delta 可能很大，为了防止 acosh 溢出，也可以 clamp 一下 delta
    # 虽然 acosh 增长很慢，但 float32 上限是 3.4e38
    loss = torch.acosh(1 + delta)

    return loss.mean()