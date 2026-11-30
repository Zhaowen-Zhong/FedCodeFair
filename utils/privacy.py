"""FedCodeFair-B 的隐私原语。

两类机制：
1. 确定性加密（盲匹配）：客户端把物品 ID 用带密钥的哈希映射成 token 上传，
   服务器只能比较 token 是否相等（求交集），无法还原物品 ID。
   对应 `结构细节` (五)(1) 与 F2PGNN 的"客户端加密物品 ID 上传、服务器匹配加密物品"。
2. LDP 加噪：元梯度上传前先裁剪 L2 范数，再叠加高斯噪声（σ = clip / ε），
   对应 `结构细节` (五) 与 F2PGNN 的 LDP 梯度加噪。
"""

import hashlib

import torch


def encrypt_ids(ids, key=b"fedcodefair-b", digest_size=8):
    """把物品 ID 集合映射成固定长度 token 列表（确定性，跨客户端一致）。

    用 blake2b 的 keyed 模式：同一 key 下同一 ID 必然得到同一 token，
    不同 key 之间不可关联；digest_size=8 即 64-bit，碰撞概率对 1682 个物品可忽略。
    """
    tokens = []
    for i in ids:
        tokens.append(
            hashlib.blake2b(str(int(i)).encode(), key=key, digest_size=digest_size).hexdigest()
        )
    return tokens


def clip_tensors(tensors, clip_norm):
    """按全局 L2 范数裁剪一组张量（就地返回新张量列表）。"""
    if clip_norm is None or clip_norm <= 0:
        return tensors
    total = torch.sqrt(sum((t.detach().float() ** 2).sum() for t in tensors) + 1e-12)
    scale = torch.clamp(torch.tensor(clip_norm, device=total.device) / total, max=1.0)
    return [t.detach() * scale for t in tensors]


def ldp_noise(tensors, epsilon, clip_norm=1.0, delta=1e-5, generator=None):
    """LDP：裁剪 + 高斯加噪。ε 越小噪声越大；ε<=0 视为不加噪（消融用）。"""
    clipped = clip_tensors(tensors, clip_norm)
    if epsilon is None or epsilon <= 0:
        return clipped
    # 经典高斯机制：σ = Δ·sqrt(2 ln(1.25/δ)) / ε，Δ 为 L2 敏感度（即裁剪阈值）
    sigma = clip_norm * (2.0 * torch.log(torch.tensor(1.25 / delta))).sqrt().item() / epsilon
    noisy = []
    for t in clipped:
        noise = torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=generator) * sigma
        noisy.append(t + noise)
    return noisy


def count_bits(int_values, codebook_size):
    """码序列的通信量（比特）：每个码 log2(K) 比特，向上取整。"""
    import math

    bits_per_code = math.ceil(math.log2(max(codebook_size, 2)))
    return int(len(int_values) * bits_per_code)
