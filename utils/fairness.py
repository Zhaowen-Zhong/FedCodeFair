"""FedCodeFair-B 的公平性组件。

三类用途（对应 B 版 4.2 / 结构细节（三）双层公平）：
1. 输出层公平：按"码空间分组"（不用敏感属性）统计各组平均表现，
   表现好的组降低梯度权重、表现差的组提高梯度权重 —— F²PGNN 的群体梯度缩放，
   但群体由码分布决定而非人口属性。
2. 表示层公平：组间码分布差异（JS 散度）+ 组内熵，作为正则项，防止某个群体的
   语义空间坍缩到少数几个码上。
3. 评测层公平：用真实敏感属性算群体 Recall/NDCG 差距（只在评测路径出现）。
"""

import torch
import torch.nn.functional as F


def js_divergence(p, q, eps=1e-8):
    """Jensen-Shannon 散度，p/q 为同一 support 上的概率向量（可批量）。"""
    m = 0.5 * (p + q)
    kl_pm = (p * torch.log((p + eps) / (m + eps))).sum(dim=-1)
    kl_qm = (q * torch.log((q + eps) / (m + eps))).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def code_distribution(codes, num_codes, weights=None):
    """把一组码（一维 long 张量）变成 num_codes 维的概率分布。"""
    counts = torch.bincount(codes.long(), minlength=num_codes).float()
    if weights is not None:
        counts = counts * 0.0 + counts  # 预留：加权统计
    return counts / (counts.sum() + 1e-8)


def group_js_loss(codes, groups, num_codes, min_group_size=2):
    """表示层公平正则。

    codes: [n, H] 用户码；groups: [n] 码空间分组 id。
    组由第 0 级码定义，因此在第 1..H-1 级上比较"组内分布"与"全局分布"：
      - JS 散度：让各群体在细粒度码上的分布尽量一致（不因群体不同而坍缩到不同子空间）
      - 组内熵：避免整个组集中在少数几个码上
    返回 (loss, stats)。
    """
    n, H = codes.shape
    device = codes.device
    if n == 0 or H <= 1:
        return torch.zeros((), device=device), {}

    js_terms, ent_terms = [], []
    for h in range(1, H):
        p_all = code_distribution(codes[:, h], num_codes)
        for g in torch.unique(groups):
            mask = groups == g
            if int(mask.sum()) < min_group_size:
                continue
            p_g = code_distribution(codes[mask, h], num_codes)
            js_terms.append(js_divergence(p_g.unsqueeze(0), p_all.unsqueeze(0)))
            ent = -(p_g * torch.log(p_g + 1e-8)).sum()
            ent_terms.append(ent)

    if not js_terms:
        return torch.zeros((), device=device), {"js": 0.0, "entropy": 0.0}

    js = torch.stack(js_terms).mean()
    ent = torch.stack(ent_terms).mean()
    # JS 越小越好、熵越大越好
    loss = js - 0.1 * ent
    return loss, {"js": float(js.detach()), "entropy": float(ent.detach())}


def output_fair_weights(sample_losses, group_ids, strength=1.0, clip=(0.5, 2.0)):
    """输出层公平：按组平均损失反向缩放样本权重。

    平均损失高的组（表现差）权重 > 1，梯度被放大；表现好的组权重 < 1。
    这正是 F²PGNN "表现好的群体降低学习率、表现差的提高"的等价实现
    （在固定 lr 下缩放梯度，与缩放 lr 等效）。
    """
    device = sample_losses.device
    if group_ids is None:
        return torch.ones_like(sample_losses)

    group_losses = {}
    for g in torch.unique(group_ids):
        mask = group_ids == g
        group_losses[int(g)] = sample_losses[mask].mean().detach()

    overall = torch.stack(list(group_losses.values())).mean()
    scale = {}
    for g, l in group_losses.items():
        s = (l / (overall + 1e-8)) ** strength
        scale[g] = float(torch.clamp(s, clip[0], clip[1]))

    w = torch.ones_like(sample_losses)
    for g, s in scale.items():
        w[group_ids == g] = s
    return w
