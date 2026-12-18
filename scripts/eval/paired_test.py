"""配对检验：同一批用户上比较两个模型（如 图注入开 vs 关）。

用途：判断 ML-1M 上"图注入 −14.4%"是真实效应还是单划分噪声。
方法：逐用户 Recall@10 → 配对 t 检验 + Wilcoxon 符号秩 + bootstrap 置信区间。
"""

import configparser
import os
import sys

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, ".")
from utils.utils import get_split_dataset  # noqa: E402

K = 10


def load_model(bdir, i):
    m = torch.load(os.path.join(bdir, "best_client_model_%d.pth" % i),
                   map_location="cpu", weights_only=False)
    m.eval()
    m.device = torch.device("cpu")
    for attr, val in (("A_w", None), ("distill_loss", "mse"), ("bucket_mix", None),
                      ("user_code1", None), ("proto_pos_f", None),
                      ("proto_pos_c", None), ("proto_neg", None)):
        if not hasattr(m, attr):
            setattr(m, attr, val)
    return m


def per_user_recall(cfg_path, run, ds_list, gid_off, n_users):
    cfg = configparser.ConfigParser()
    cfg.read(cfg_path, encoding="utf-8")
    bdir = os.path.join("log", "FedCodeFair", run, "best_model")
    out = {}
    for i, ds in enumerate(ds_list):
        m = load_model(bdir, i)
        with torch.no_grad():
            u_all = m._user_repr(torch.arange(ds.user_num)).cpu().numpy()
            I = m.embedding_item.weight.detach().cpu().numpy()
        tr = ds.trainset > 0
        try:
            va = ds.validset > 0
        except Exception:
            va = np.zeros_like(tr)
        te = ds.testset > 0
        masked = tr | va
        for u in range(ds.user_num):
            gt = np.nonzero(te[u] & ~masked[u])[0]
            if gt.size == 0:
                continue
            s = I @ u_all[u]
            s[masked[u]] = -1e9
            topk = np.argpartition(-s, K)[:K]
            out[gid_off[i] + u] = len(set(topk.tolist()) & set(gt.tolist())) / len(gt)
    return out


def main():
    cfg_path, run_a, run_b = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = configparser.ConfigParser()
    cfg.read(cfg_path, encoding="utf-8")
    client_num = cfg.getint("dataset", "client_num")
    ds_list = get_split_dataset(cfg["dataset"], client_num)
    gid_off, off = [], 0
    for d in ds_list:
        gid_off.append(off)
        off += d.user_num
    n_users = off

    a = per_user_recall(cfg_path, run_a, ds_list, gid_off, n_users)
    b = per_user_recall(cfg_path, run_b, ds_list, gid_off, n_users)
    common = sorted(set(a) & set(b))
    xa = np.array([a[g] for g in common])
    xb = np.array([b[g] for g in common])
    diff = xa - xb

    print("")
    print("=== 配对检验（A=%s, B=%s）===" % (run_a, run_b))
    print("共同用户数: %d" % len(common))
    print("A 均值: %.4f   B 均值: %.4f   差值: %+.4f" % (xa.mean(), xb.mean(), diff.mean()))
    t_stat, t_p = stats.ttest_rel(xa, xb)
    print("配对 t 检验: t=%.3f, p=%.2e" % (t_stat, t_p))
    try:
        w_stat, w_p = stats.wilcoxon(xa, xb)
        print("Wilcoxon 符号秩: W=%.1f, p=%.2e" % (w_stat, w_p))
    except Exception as e:
        print("Wilcoxon 失败:", e)

    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(diff), len(diff))
        boots.append(diff[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print("Bootstrap 95%% 置信区间: [%+.4f, %+.4f]" % (lo, hi))
    print("A 更好的用户比例: %.3f   B 更好的用户比例: %.3f" %
          (np.mean(diff > 0), np.mean(diff < 0)))


if __name__ == "__main__":
    main()
