"""统一候选数量下，重新对比四种邻居来源的 P@k / R@k。

所有方法的候选数都固定为 k，避免"码桶太小导致精度虚高"的问题。
"""

import configparser
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from utils.utils import get_split_dataset  # noqa: E402

K = 10


def jaccard_gt(train_mats, topk=10, min_items=3):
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


def local_two_hop(train_mats, k=K):
    reach = {}
    off = 0
    for m in train_mats:
        n = m.shape[0]
        B = (m > 0).astype(np.float32)
        A = B @ B.T
        np.fill_diagonal(A, 0)
        A2 = (A @ A > 0).astype(np.float32)
        for u in range(n):
            gid = off + u
            one = [off + int(j) for j in np.nonzero(A[u] > 0)[0]]
            two = [off + int(j) for j in np.nonzero(A2[u] > 0)[0] if j != u]
            reach[gid] = list(dict.fromkeys(one + two))[:k]
        off += n
    return reach


def code_neighbors(codes, th=2, k=K):
    buckets = {}
    for g, c in codes.items():
        kk = min(th, len(c))
        buckets.setdefault((kk, tuple(int(x) for x in c[:kk])), []).append(g)
    out = {}
    for g, c in codes.items():
        kk = min(th, len(c))
        cand = [x for x in buckets[(kk, tuple(int(x) for x in c[:kk]))] if x != g]
        out[g] = cand[:k]
    return out


def eval_fixed(neigh, gt, k=K, n_users=None, rng=None):
    """只对"候选数 >= k"的用户计算，保证四种方法公平。"""
    ps, rs = [], []
    for u, truth in gt.items():
        pred = neigh.get(u, [])
        if len(pred) < k:
            continue
        t = set(truth)
        if not t:
            continue
        hits = sum(1 for p in pred[:k] if p in t)
        ps.append(hits / k)
        rs.append(hits / len(t))
    return np.mean(ps) if ps else 0.0, np.mean(rs) if rs else 0.0, len(ps)


def main():
    cfg_path, run_name = sys.argv[1], sys.argv[2]
    cfg = configparser.ConfigParser()
    cfg.read(cfg_path, encoding="utf-8")
    client_num = cfg.getint("dataset", "client_num")

    ds_list = get_split_dataset(cfg["dataset"], client_num)
    off, gid_off = 0, []
    for d in ds_list:
        gid_off.append(off)
        off += d.user_num
    n_users = off
    gt, X = jaccard_gt([d.trainset for d in ds_list])

    local = local_two_hop([d.trainset for d in ds_list])

    bdir = os.path.join("log", "FedCodeFair", run_name, "best_model")
    codes = {}
    for i, ds in enumerate(ds_list):
        model = torch.load(os.path.join(bdir, f"best_client_model_{i}.pth"),
                           map_location="cuda", weights_only=False)
        model.eval()
        for attr, val in (('A_w', None), ('distill_loss', 'mse'), ('bucket_mix', None),
                          ('user_code1', None), ('proto_pos_f', None),
                          ('proto_pos_c', None), ('proto_neg', None)):
            if not hasattr(model, attr):
                setattr(model, attr, val)
        with torch.no_grad():
            c = model.quantize_users().cpu().numpy()
        for u in range(ds.user_num):
            codes[gid_off[i] + u] = c[u]
    code_nb = code_neighbors(codes, 2)

    rng = np.random.default_rng(0)
    rand_nb = {}
    for g in range(n_users):
        rand_nb[g] = [int(x) for x in rng.choice(np.delete(np.arange(n_users), g), 20, replace=False)]

    # 集中式聚类上界
    embs = {}
    for i, ds in enumerate(ds_list):
        model = torch.load(os.path.join(bdir, f"best_client_model_{i}.pth"),
                           map_location="cuda", weights_only=False)
        model.eval()
        w = model.embedding_user.weight[gid_off[i]:gid_off[i] + ds.user_num].detach().cpu().numpy()
        for u in range(ds.user_num):
            embs[gid_off[i] + u] = w[u]
    E = np.stack([embs[g] for g in range(n_users)])
    from sklearn.cluster import KMeans
    lab = KMeans(n_clusters=cfg.getint("train", "user_cluster_num", fallback=64),
                 n_init=5, random_state=42).fit(E).labels_
    buckets = {}
    for g, l in enumerate(lab):
        buckets.setdefault(int(l), []).append(g)
    km_nb = {g: [x for x in buckets[int(l)] if x != g][:20] for g, l in enumerate(lab)}

    print(f"\n=== 统一候选数 k={K}（只统计候选足够多的用户）===")
    print(f"{'方法':<22}{'P@10':>8}{'R@10':>8}{'用户数':>8}")
    for tag, nb in (("本地交互二跳", local), ("码共现图", code_nb),
                    ("随机", rand_nb), ("集中式聚类(上界)", km_nb)):
        p, r, n = eval_fixed(nb, gt)
        print(f"{tag:<22}{p:>8.4f}{r:>8.4f}{n:>8}")


if __name__ == "__main__":
    main()
