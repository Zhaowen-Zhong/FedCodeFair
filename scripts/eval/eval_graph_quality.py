"""实验 1：码共现图召回的"语义邻居"到底准不准。

思路：用真实的共同交互作为标准答案，比较三种邻居召回方式：
  A. 码共现图（我们的，服务器只见整数码）
  B. NCL 式：对用户 embedding 做 k-means，同簇即邻居（集中式，需要 embedding）
  C. 随机邻居（下界）

指标：Precision@10 / Recall@10 / NDCG@10（相对"共同交互最多的 10 个用户"）

用法：
  python eval_graph_quality.py <config.ini> <run_name> [sem_threshold]
"""

import configparser
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")

from utils.utils import get_split_dataset, get_model  # noqa: E402


def jaccard_neighbors(train_mats, topk=10, min_items=3):
    """全局用户两两 Jaccard，返回每个用户的 top-k 邻居（排除自己）。"""
    n_users = sum(m.shape[0] for m in train_mats)
    n_items = train_mats[0].shape[1]
    X = np.zeros((n_users, n_items), dtype=np.float32)
    off = 0
    for m in train_mats:
        X[off:off + m.shape[0]] = (m > 0)
        off += m.shape[0]

    sizes = X.sum(1)
    inter = X @ X.T                      # 共同交互数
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


def code_neighbors(codes_by_gid, sem_threshold=2, cap=20):
    """按共享前缀分桶（与 build_code_cooccurrence_graph 的 1 跳一致）。"""
    buckets = {}
    for gid, c in codes_by_gid.items():
        th = min(sem_threshold, len(c))
        buckets.setdefault((th, tuple(int(x) for x in c[:th])), []).append(gid)
    out = {}
    for gid, c in codes_by_gid.items():
        th = min(sem_threshold, len(c))
        key = (th, tuple(int(x) for x in c[:th]))
        cand = [g for g in buckets[key] if g != gid]
        out[gid] = cand[:cap]
    return out


def kmeans_neighbors(embs, k=64, cap=20):
    """NCL 式：对 embedding 做 k-means，同簇即邻居。"""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(embs)
    labels = km.labels_
    buckets = {}
    for gid, lab in enumerate(labels):
        buckets.setdefault(int(lab), []).append(gid)
    out = {}
    for gid, lab in enumerate(labels):
        cand = [g for g in buckets[int(lab)] if g != gid]
        out[gid] = cand[:cap]
    return out


def evaluate(neigh, gt, cap=10):
    """P@10 / R@10 / NDCG@10，只对"有标准答案"的用户计算。"""
    ps, rs, ndcgs = [], [], []
    for u, truth in gt.items():
        tset = set(truth)
        if not tset:
            continue
        pred = [x for x in neigh.get(u, [])][:cap]
        hits = [1 if p in tset else 0 for p in pred]
        ps.append(sum(hits) / max(len(pred), 1))
        rs.append(sum(hits) / len(tset))
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(tset), cap)))
        ndcgs.append(dcg / max(idcg, 1e-9))
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(ndcgs)), len(ps)


def main():
    cfg_path, run_name = sys.argv[1], sys.argv[2]
    sem_th = int(sys.argv[3]) if len(sys.argv) > 3 else 2

    cfg = configparser.ConfigParser()
    cfg.read(cfg_path)
    ddict = cfg["dataset"]
    client_num = cfg.getint("dataset", "client_num")
    cluster_num = cfg.getint("train", "cluster_num")
    user_cluster_num = cfg.getint("train", "user_cluster_num", fallback=64)
    usid_len = cfg.getint("model", "user_sid_length", fallback=3)

    ds_list = get_split_dataset(ddict, client_num)
    off = 0
    gid_off = []
    for d in ds_list:
        gid_off.append(off)
        off += d.user_num
    n_users = off
    print(f"用户 {n_users}, 客户端 {client_num}", flush=True)

    gt, X = jaccard_neighbors([d.trainset for d in ds_list])
    print(f"有标准答案的用户: {len(gt)}", flush=True)

    # ---- 载入 best_model，提取用户码与 embedding ----
    bdir = os.path.join("log", "FedCodeFair", run_name, "best_model")
    dummy_sid = torch.zeros(ds_list[0].item_num, usid_len, dtype=torch.long)
    codes_by_gid, embs = {}, {}
    for i, ds in enumerate(ds_list):
        p = os.path.join(bdir, f"best_client_model_{i}.pth")
        model = torch.load(p, map_location="cuda", weights_only=False)
        model.eval()
        with torch.no_grad():
            codes = model.quantize_users().cpu().numpy()
            e = model.embedding_user.weight[gid_off[i]:gid_off[i] + ds.user_num].detach().cpu().numpy()
        for u in range(ds.user_num):
            gid = gid_off[i] + u
            codes_by_gid[gid] = codes[u]
            embs[gid] = e[u]
        if i == 0:
            print("码形状:", codes.shape, flush=True)

    emb_mat = np.stack([embs[g] for g in range(n_users)])
    print("embedding 矩阵:", emb_mat.shape, flush=True)

    rng = np.random.default_rng(0)
    all_ids = np.arange(n_users)
    rand_neigh = {u: [int(x) for x in rng.choice(np.delete(all_ids, u), 20, replace=False)]
                  for u in range(n_users)}

    results = {}
    results["A 码共现图（我们的）"] = evaluate(code_neighbors(codes_by_gid, sem_th), gt)
    results["B NCL 式聚类（集中式）"] = evaluate(kmeans_neighbors(emb_mat, k=user_cluster_num), gt)
    results["C 随机邻居"] = evaluate(rand_neigh, gt)

    print("\n=== 邻居召回质量（相对真实共同交互）===")
    print(f"{'方法':<26}{'P@10':>8}{'R@10':>8}{'NDCG@10':>10}{'用户数':>8}")
    for k, v in results.items():
        print(f"{k:<26}{v[0]:>8.4f}{v[1]:>8.4f}{v[2]:>10.4f}{v[3]:>8}")

    with open(f"graph_quality_{run_name}.json", "w", encoding="utf-8") as f:
        json.dump({k: {"P@10": v[0], "R@10": v[1], "NDCG@10": v[2], "n": v[3]}
                   for k, v in results.items()}, f, ensure_ascii=False, indent=2)
    print(f"\n已保存 graph_quality_{run_name}.json")


if __name__ == "__main__":
    main()
