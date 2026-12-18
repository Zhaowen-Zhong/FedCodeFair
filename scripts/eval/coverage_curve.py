"""覆盖-精度权衡曲线：改变前缀阈值（桶大小），看精度与覆盖率如何变化。

输出：每个阈值下，码图邻居的 P@10、以及"能拿到 >=10 个码邻居的用户比例"（覆盖率）。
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


def code_neighbors(codes, th, cap=50):
    buckets = {}
    for g, c in codes.items():
        kk = min(th, len(c))
        buckets.setdefault((kk, tuple(int(x) for x in c[:kk])), []).append(g)
    out = {}
    for g, c in codes.items():
        kk = min(th, len(c))
        out[g] = [x for x in buckets[(kk, tuple(int(x) for x in c[:kk]))] if x != g][:cap]
    return out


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

    rng = np.random.default_rng(0)
    rand = {g: [int(x) for x in rng.choice(np.delete(np.arange(n_users), g), 10, replace=False)]
            for g in range(n_users)}

    def ev(nb, require_k=True):
        ps, cov = [], 0
        for u, truth in gt.items():
            pred = nb.get(u, [])
            if len(pred) >= K:
                cov += 1
            if require_k and len(pred) < K:
                continue
            t = set(truth)
            if not t or not pred:
                continue
            hits = sum(1 for p in pred[:K] if p in t)
            ps.append(hits / min(len(pred), K))
        return (np.mean(ps) if ps else 0.0), cov / max(len(gt), 1)

    p_rand, _ = ev(rand)
    print(f"\n=== 覆盖-精度权衡（随机基线 P@10={p_rand:.4f}）===")
    print(f"{'前缀阈值':<10}{'平均候选数':>12}{'覆盖率(>=10)':>14}{'P@10':>8}{'相对随机':>10}")
    for th in (1, 2, 3):
        nb = code_neighbors(codes, th)
        avg = np.mean([len(v) for v in nb.values()])
        p, cov = ev(nb)
        print(f"{th:<10}{avg:>12.1f}{cov:>14.4f}{p:>8.4f}{p / max(p_rand, 1e-9):>9.1f}×")


if __name__ == "__main__":
    main()
