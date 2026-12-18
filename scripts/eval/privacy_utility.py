"""隐私-效用曲线：用户上传的码级数 L 如何影响邻居检索质量。

L 越小 = 隐私越强（服务器知道的越少），但语义分辨率越低。
这是综述里"放宽隐私需求 / 用户如何控制隐私偏好"那条开放问题的直接量化。
"""

import configparser
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from utils.utils import get_split_dataset  # noqa: E402
from eval_graph_quality2 import (center_sim_neighbors, evaluate, jaccard_neighbors,  # noqa: E402
                                kmeans_neighbors, prefix_neighbors)


def center_sim_levels(codes, centers, L, cap=20):
    n = len(codes)
    mat = np.zeros((n, centers[0].shape[1]), dtype=np.float32)
    for g in range(n):
        c = codes[g][:L]
        acc = np.zeros(centers[0].shape[1], dtype=np.float32)
        for h, val in enumerate(c):
            acc += centers[h][int(val)]
        mat[g] = acc / max(len(c), 1)
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    sim = mat @ mat.T
    np.fill_diagonal(sim, -2.0)
    idx = np.argsort(-sim, axis=1)[:, :cap]
    return {g: [int(x) for x in idx[g]] for g in range(n)}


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
            codes[gid_off[i] + u] = c[u]
            embs[gid_off[i] + u] = e[u]

    emb_mat = np.stack([embs[g] for g in range(n_users)])

    print("\n=== 隐私级别 L（上传码级数）与检索质量 ===")
    print(f"{'L':<4}{'前缀P@10':>10}{'前缀R@10':>10}{'中心P@10':>10}{'中心R@10':>10}{'中心NDCG':>10}")
    for L in (1, 2, 3):
        a = evaluate(prefix_neighbors(codes, L), gt)
        b = evaluate(center_sim_levels(codes, centers, L), gt)
        print(f"{L:<4}{a[0]:>10.4f}{a[1]:>10.4f}{b[0]:>10.4f}{b[1]:>10.4f}{b[2]:>10.4f}")

    c = evaluate(kmeans_neighbors(emb_mat, user_cluster_num), gt)
    rng = np.random.default_rng(0)
    all_ids = np.arange(n_users)
    rand = {u: [int(x) for x in rng.choice(np.delete(all_ids, u), 20, replace=False)]
            for u in range(n_users)}
    d = evaluate(rand, gt)
    print(f"{'上界':<4}{'':>10}{'':>10}{c[0]:>10.4f}{c[1]:>10.4f}{c[2]:>10.4f}   ← NCL 集中式聚类")
    print(f"{'下界':<4}{'':>10}{'':>10}{d[0]:>10.4f}{d[1]:>10.4f}{d[2]:>10.4f}   ← 随机")


if __name__ == "__main__":
    main()
