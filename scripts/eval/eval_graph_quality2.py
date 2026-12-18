"""实验 1 扩展：比较四种"零嵌入"邻居召回方式。

A 精确前缀匹配        —— 现有码共现图的做法
B 码中心相似度        —— 服务器用码本中心算相似度，仍不接触用户嵌入（新）
C NCL 式聚类（集中式） —— 上界，但服务器要看 embedding
D 随机                —— 下界
"""

import configparser
import io
import json
import os
import re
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
    return gt


def prefix_neighbors(codes, th=2, cap=20):
    buckets = {}
    for g, c in codes.items():
        key = (min(th, len(c)), tuple(int(x) for x in c[:min(th, len(c))]))
        buckets.setdefault(key, []).append(g)
    out = {}
    for g, c in codes.items():
        key = (min(th, len(c)), tuple(int(x) for x in c[:min(th, len(c))]))
        out[g] = [x for x in buckets[key] if x != g][:cap]
    return out


def center_sim_neighbors(codes, centers, cap=20):
    """用码本中心的余弦相似度检索；只用到码和码本，不接触用户嵌入。"""
    n = len(codes)
    H = len(centers)
    # 每个用户表示为 各级码中心拼接后平均（只用码本）
    mat = np.zeros((n, centers[0].shape[1]), dtype=np.float32)
    for g in range(n):
        c = codes[g]
        acc = np.zeros(centers[0].shape[1], dtype=np.float32)
        for h in range(min(H, len(c))):
            acc += centers[h][int(c[h])]
        mat[g] = acc / max(min(H, len(c)), 1)
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norm, 1e-9)
    sim = mat @ mat.T
    np.fill_diagonal(sim, -2.0)
    idx = np.argsort(-sim, axis=1)[:, :cap]
    return {g: [int(x) for x in idx[g]] for g in range(n)}


def kmeans_neighbors(embs, k=64, cap=20):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(embs)
    labels = km.labels_
    buckets = {}
    for g, lab in enumerate(labels):
        buckets.setdefault(int(lab), []).append(g)
    return {g: [x for x in buckets[int(lab)] if x != g][:cap] for g, lab in enumerate(labels)}


def evaluate(neigh, gt, cap=10):
    ps, rs, nd = [], [], []
    for u, truth in gt.items():
        tset = set(truth)
        if not tset:
            continue
        pred = neigh.get(u, [])[:cap]
        hits = [1 if p in tset else 0 for p in pred]
        ps.append(sum(hits) / max(len(pred), 1))
        rs.append(sum(hits) / len(tset))
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(tset), cap)))
        nd.append(dcg / max(idcg, 1e-9))
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(nd)), len(ps)


def main():
    cfg_path, run_name = sys.argv[1], sys.argv[2]
    cfg = configparser.ConfigParser()
    cfg.read(cfg_path, encoding="utf-8")
    client_num = cfg.getint("dataset", "client_num")
    user_cluster_num = cfg.getint("train", "user_cluster_num", fallback=64)

    ds_list = get_split_dataset(cfg["dataset"], client_num)
    off, gid_off = 0, []
    for d in ds_list:
        gid_off.append(off)
        off += d.user_num
    n_users = off
    gt = jaccard_neighbors([d.trainset for d in ds_list])
    print(f"用户 {n_users}, 有标准答案 {len(gt)}", flush=True)

    bdir = os.path.join("log", "FedCodeFair", run_name, "best_model")
    codes, embs, centers = {}, {}, None
    for i, ds in enumerate(ds_list):
        model = torch.load(os.path.join(bdir, f"best_client_model_{i}.pth"),
                           map_location="cuda", weights_only=False)
        model.eval()
        with torch.no_grad():
            c = model.quantize_users().cpu().numpy()
            e = model.embedding_user.weight[gid_off[i]:gid_off[i] + ds.user_num].detach().cpu().numpy()
            if centers is None:
                centers = [cb.weight.detach().cpu().numpy().astype(np.float32)
                           for cb in model.user_codebook]
        for u in range(ds.user_num):
            g = gid_off[i] + u
            codes[g] = c[u]
            embs[g] = e[u]

    emb_mat = np.stack([embs[g] for g in range(n_users)])
    rng = np.random.default_rng(0)
    all_ids = np.arange(n_users)
    rand_neigh = {u: [int(x) for x in rng.choice(np.delete(all_ids, u), 20, replace=False)]
                  for u in range(n_users)}

    res = {}
    res["A 精确前缀匹配"] = evaluate(prefix_neighbors(codes, 2), gt)
    res["B 码中心相似度"] = evaluate(center_sim_neighbors(codes, centers), gt)
    res["C NCL 聚类（集中式）"] = evaluate(kmeans_neighbors(emb_mat, user_cluster_num), gt)
    res["D 随机"] = evaluate(rand_neigh, gt)

    print("\n=== 邻居召回质量 ===")
    print(f"{'方法':<22}{'P@10':>8}{'R@10':>8}{'NDCG@10':>9}")
    for k, v in res.items():
        print(f"{k:<22}{v[0]:>8.4f}{v[1]:>8.4f}{v[2]:>9.4f}")

    with open(f"graph_quality_v2_{run_name}.json", "w", encoding="utf-8") as f:
        json.dump({k: {"P@10": v[0], "R@10": v[1], "NDCG@10": v[2]} for k, v in res.items()},
                  f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
