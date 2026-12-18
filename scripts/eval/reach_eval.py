"""跨客户端可达性实验（Reach）。

对比三种"邻居来源"能覆盖用户真实相似邻居的比例：
  A 本地交互图二跳 —— 联邦约束下客户端真实可得的邻居（只能看到本客户端用户）
  B 码共现图       —— 用码在服务器侧连接全部用户
  C 并集
并计算"只有码图能找到"的独特贡献。

用法：python reach_eval.py <config.ini> <run_name> [sem_threshold]
"""

import configparser
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from utils.utils import get_split_dataset  # noqa: E402


def jaccard_neighbors(train_mats, topk=10, min_items=3):
    n_users = sum(m.shape[0] for m in train_mats)
    n_items = train_mats[0].shape[1]
    X = np.zeros((n_users, n_items), dtype=np.float32)
    off = 0
    for m in train_mats:
        X[off:off + m.shape[0]] = (m > 0)
        off += m.shape[0]
    sizes = X.sum(1)
    inter = X @ X.T
    union = sizes[:, None] + sizes[None, :] - inter
    jac = inter / np.maximum(union, 1e-9)
    np.fill_diagonal(jac, -1.0)
    gt = {}
    for u in range(n_users):
        if sizes[u] < min_items:
            continue
        order = np.argsort(-jac[u])[:topk]
        gt[u] = [int(v) for v in order if jac[u, v] > 0]
    return gt, X


def local_two_hop(train_mats, cap=20):
    """每个用户在本客户端内、经物品二跳可达的用户集合（联邦约束下真实可得）。"""
    reach = {}
    off = 0
    for m in train_mats:
        n = m.shape[0]
        B = (m > 0).astype(np.float32)
        A = B @ B.T                      # 共享物品
        np.fill_diagonal(A, 0)
        A2 = (A @ A > 0).astype(np.float32)   # 二跳
        for u in range(n):
            gid = off + u
            one = [off + int(j) for j in np.nonzero(A[u] > 0)[0]]
            two = [off + int(j) for j in np.nonzero(A2[u] > 0)[0] if j != u]
            reach[gid] = list(dict.fromkeys(one + two))[:cap]
        off += n
    return reach


def code_neighbors(codes, th=2, cap=20):
    buckets = {}
    for g, c in codes.items():
        k = min(th, len(c))
        buckets.setdefault((k, tuple(int(x) for x in c[:k])), []).append(g)
    out = {}
    for g, c in codes.items():
        k = min(th, len(c))
        cand = [x for x in buckets[(k, tuple(int(x) for x in c[:k]))] if x != g]
        out[g] = cand[:cap]
    return out


def main():
    cfg_path, run_name = sys.argv[1], sys.argv[2]
    th = int(sys.argv[3]) if len(sys.argv) > 3 else 2

    cfg = configparser.ConfigParser()
    cfg.read(cfg_path, encoding="utf-8")
    client_num = cfg.getint("dataset", "client_num")

    ds_list = get_split_dataset(cfg["dataset"], client_num)
    off, gid_off = 0, []
    for d in ds_list:
        gid_off.append(off)
        off += d.user_num
    n_users = off

    gt, _ = jaccard_neighbors([d.trainset for d in ds_list])
    local = local_two_hop([d.trainset for d in ds_list])

    # 取训练好的用户码
    bdir = os.path.join("log", "FedCodeFair", run_name, "best_model")
    codes = {}
    for i, ds in enumerate(ds_list):
        model = torch.load(os.path.join(bdir, f"best_client_model_{i}.pth"),
                           map_location="cuda", weights_only=False)
        model.eval()
        # 兼容旧 checkpoint：补齐后续版本才有的属性
        for attr, val in (('A_w', None), ('distill_loss', 'mse'), ('bucket_mix', None),
                          ('user_code1', None), ('proto_pos_f', None),
                          ('proto_pos_c', None), ('proto_neg', None)):
            if not hasattr(model, attr):
                setattr(model, attr, val)
        with torch.no_grad():
            c = model.quantize_users().cpu().numpy()
        for u in range(ds.user_num):
            codes[gid_off[i] + u] = c[u]
    code_nb = code_neighbors(codes, th)

    # 随机对照：同样数量的随机邻居，用同一套 GT 计算
    rng = np.random.default_rng(0)
    all_ids = np.arange(n_users)
    rand_nb = {}
    for g in range(n_users):
        k = len(code_nb.get(g, [])) or 20
        rand_nb[g] = [int(x) for x in rng.choice(np.delete(all_ids, g), min(k, n_users - 1), replace=False)]

    hit_l, hit_c, hit_u, uniq = [], [], [], []
    hit_r = []
    code_new_ratio = []
    for u, truth in gt.items():
        t = set(truth)
        if not t:
            continue
        L, C = set(local.get(u, [])), set(code_nb.get(u, []))
        R = set(rand_nb.get(u, []))
        hit_l.append(len(t & L) / len(t))
        hit_c.append(len(t & C) / len(t))
        hit_u.append(len(t & (L | C)) / len(t))
        uniq.append(len(t & C - L) / len(t))
        hit_r.append(len(t & R) / len(t))
        if C:
            code_new_ratio.append(len(C - L) / len(C))

    print(f"\n=== 跨客户端可达性（run={run_name}, 前缀阈值={th}, 用户数={len(hit_l)}）===")
    print(f"  本地交互图二跳 命中真实邻居比例 : {np.mean(hit_l):.4f}")
    print(f"  码共现图       命中真实邻居比例 : {np.mean(hit_c):.4f}")
    print(f"  随机邻居（同数量）命中比例     : {np.mean(hit_r):.4f}   ← 对照")
    print(f"  两者并集       命中真实邻居比例 : {np.mean(hit_u):.4f}")
    print(f"  **码图独有命中**（本地找不到） : {np.mean(uniq):.4f}")
    print(f"  码邻居中「本地二跳完全没有」的比例: {np.mean(code_new_ratio):.4f}")
    print(f"\n  覆盖率提升（并集 / 本地）      : {np.mean(hit_u) / max(np.mean(hit_l), 1e-9):.2f}×")

    iso_users = [u for u in gt if len(local.get(u, [])) == 0]
    zero_local = [u for u in gt if len(set(gt[u]) & set(local.get(u, []))) == 0]
    rescue = [u for u in zero_local if len(set(gt[u]) & set(code_nb.get(u, []))) > 0]
    print(f"\n  本地二跳完全没有邻居的用户比例     : {len(iso_users)/len(gt):.4f}")
    print(f"  本地命中为 0 的用户比例            : {len(zero_local)/len(gt):.4f}")
    print(f"  其中码图能救回（命中>0）的比例     : {len(rescue)/max(len(zero_local),1):.4f}")


if __name__ == "__main__":
    main()
