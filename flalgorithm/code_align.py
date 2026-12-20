"""对齐后用户码号 remap 的纯 numpy 工具（2026-12-20，回应芮老师反馈 #1）。

背景
----
``aggregate_codebooks()`` 用 ``_hungarian_match(local, ref)`` 把客户端码本中心对齐到
服务器 ref 编号后再平均（``tmp[order] = local``），但 ``client_upload()`` 产出的
``client_user_codes`` 仍是客户端**本地编号**。若某级 ``order`` 不是恒等置换，同一个
整数码在 server 码本里就会指向另一个中心（建图 / 邻居重建 / KL / 聚类都会受影响）。

本模块只做依赖 numpy 的码号映射（方便单测，不依赖 torch）：
    local center k  ->  ref index order[k]
所以本地码号 old 应映射为 ``order[old]``。
"""

import numpy as np


def order_is_identity(order, k=None):
    """order 是否恒等置换。"""
    arr = np.asarray(order)
    if k is None:
        k = len(arr)
    return bool(np.array_equal(arr[:k], np.arange(k, dtype=arr.dtype)))


def remap_user_codes(per_user, orders):
    """把 ``{uid: np.ndarray(H_u,)}`` 从本地码号映射到 ref 编号。

    参数
    ----
    per_user : dict
        ``uid -> codes``，codes 长度 H_u（<= H）。
    orders : sequence of np.ndarray
        ``orders[h]`` 是长度 K 的整数数组，满足 ``local k -> ref index orders[h][k]``
        （与 ``_hungarian_match(local, ref)`` 的返回值语义一致）。

    返回
    ----
    (new_per_user, stats)
        new_per_user 为 remap 后的新 dict（不修改输入）；stats 含
        users / users_changed / changed_by_level / entries_by_level。
    """
    new_per_user = {}
    n_total = 0
    n_changed = 0
    H = len(orders)
    changed_by_level = np.zeros(H, dtype=np.int64)
    entries_by_level = np.zeros(H, dtype=np.int64)

    for uid, codes in per_user.items():
        c = np.asarray(codes, dtype=np.int64).copy()
        changed_any = False
        for h in range(len(c)):
            if h >= H:
                break
            old = int(c[h])
            new = int(orders[h][old])
            entries_by_level[h] += 1
            if new != old:
                changed_by_level[h] += 1
                changed_any = True
            c[h] = new
        new_per_user[uid] = c
        n_total += 1
        n_changed += int(changed_any)

    stats = {
        'users': int(n_total),
        'users_changed': int(n_changed),
        'changed_by_level': changed_by_level.tolist(),
        'entries_by_level': entries_by_level.tolist(),
    }
    return new_per_user, stats
