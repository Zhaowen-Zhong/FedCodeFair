"""覆盖-精度权衡（v2）：桶内按码中心相似度排序，只统计候选足够的用户（分母固定 K）。"""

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
    gt, _ = jaccard_gt([d.trainset for d in ds_list])

    bdir = os.path.join("log", "FedCodeFair", run_name, "best_model")
    codes, centers = {}, None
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
            if centers is None:
                centers = [cb.weight.detach().cpu().numpy().astype(np.float32)
                           for cb in model.user_codebook]
        for u in range(ds.user_num):
            codes[gid_off[i] + u] = c[u]

    H = len(centers)
    dim = centers[0].shape[1]
    vec = np.zeros((n_users, dim), dtype=np.float32)
    for g in range(n_users):
        c = codes[g]
        acc = np.zeros(dim, dtype=np.float32)
        for h in range(min(H, len(c))):
            acc += centers[h][int(c[h])]
        vec[g] = acc / max(min(H, len(c)), 1)
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)

    rng = np.random.default_rng(0)
    rand = {g: [int(x) for x in rng.choice(np.delete(np.arange(n_users), g), 10, replace=False)]
            for g in range(n_users)}

    def ev(nb):
        ps, cov = [], 0
        for u, truth in gt.items():
            pred = nb.get(u, [])
            if len(pred) >= K:
                cov += 1
            if len(pred) < K:
                continue
            t = set(truth)
            if not t:
                continue
            hits = sum(1 for p in pred[:K] if p in t)
            ps.append(hits / K)
        return (np.mean(ps) if ps else 0.0), cov / max(len(gt), 1), len(ps)

    p_rand, _, _ = ev(rand)
    print("")
    print("=== 覆盖-精度权衡 v2（桶内按码中心相似度排序）random=%.4f ===" % p_rand)
    print("%-4s%14s%14s%8s%10s%8s" % ("th", "avg_cand", "coverage", "P@10", "vs_random", "users"))

    for th in (1, 2, 3):
        buckets = {}
        for g, c in codes.items():
            kk = min(th, len(c))
            buckets.setdefault((kk, tuple(int(x) for x in c[:kk])), []).append(g)
        nb = {}
        for g, c in codes.items():
            kk = min(th, len(c))
            cand = [x for x in buckets[(kk, tuple(int(x) for x in c[:kk]))] if x != g]
            if cand:
                sims = vec[cand] @ vec[g]
                order = np.argsort(-sims)
                cand = [cand[int(j)] for j in order]
            nb[g] = cand
        avg = np.mean([len(v) for v in nb.values()])
        p, cov, n_used = ev(nb)
        print("%-4d%14.1f%14.4f%8.4f%9.1fx%8d" % (th, avg, cov, p, p / max(p_rand, 1e-9), n_used))


if __name__ == "__main__":
    main()
