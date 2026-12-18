"""隐私攻击实验：服务器只见整数码时，能泄露多少用户信息？

两种攻击：
  A. 交互重建攻击：用码重建的用户向量去预测该用户的测试物品（Recall@10）。
     对照组：完整嵌入（上界）、随机、DP 加噪嵌入。
  B. 属性推断攻击：只用码训练分类器预测性别（ML-100K 有 user_attrs），
     与随机猜测、完整嵌入对比。

用法：python privacy_attack.py <config.ini> <run>
"""

import configparser
import os
import sys

import numpy as np
import torch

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


def main():
    cfg_path, run = sys.argv[1], sys.argv[2]
    cfg = configparser.ConfigParser()
    cfg.read(cfg_path, encoding="utf-8")
    client_num = cfg.getint("dataset", "client_num")
    ds_list = get_split_dataset(cfg["dataset"], client_num)

    gid_off, off = [], 0
    for d in ds_list:
        gid_off.append(off)
        off += d.user_num
    n_users = off

    bdir = os.path.join("log", "FedCodeFair", run, "best_model")
    dim = None
    X_full = X_code = None

    rec_full, rec_code, rec_rand = [], [], []
    codes_list = []
    rng = np.random.default_rng(0)

    for i, ds in enumerate(ds_list):
        m = load_model(bdir, i)
        with torch.no_grad():
            c = m.quantize_users().cpu().numpy()
            centers = [cb.weight.detach().numpy() for cb in m.user_codebook]
            u_all = m._user_repr(torch.arange(ds.user_num)).cpu().numpy()
            I = m.embedding_item.weight.detach().cpu().numpy()
        if dim is None:
            dim = centers[0].shape[1]
            X_full = np.zeros((n_users, dim), dtype=np.float32)
            X_code = np.zeros((n_users, dim), dtype=np.float32)

        rec = np.zeros((dim,), dtype=np.float32)
        for u in range(ds.user_num):
            acc = np.zeros(dim, dtype=np.float32)
            for h in range(min(len(centers), len(c[u]))):
                acc += centers[h][int(c[u][h])]
            g = gid_off[i] + u
            X_code[g] = acc / max(min(len(centers), len(c[u])), 1)
            X_full[g] = u_all[u]
            codes_list.append(c[u])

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
            gt_s = set(gt.tolist())
            for vec, store in ((u_all[u], rec_full), (X_code[gid_off[i] + u], rec_code)):
                s = I @ vec
                s[masked[u]] = -1e9
                topk = np.argpartition(-s, K)[:K]
                store.append(len(set(topk.tolist()) & gt_s) / max(len(gt), 1))
            s = I @ rng.normal(size=(dim,)).astype(np.float32)
            s[masked[u]] = -1e9
            topk = np.argpartition(-s, K)[:K]
            rec_rand.append(len(set(topk.tolist()) & gt_s) / max(len(gt), 1))

    n = min(len(rec_full), len(rec_code), len(rec_rand))
    print("")
    print("=== 攻击 A：交互重建（run=%s）===" % run)
    print("用户数=%d" % n)
    print("%-24s%10s" % ("攻击者可用信息", "Recall@10"))
    print("%-24s%10.4f" % ("完整嵌入（上界）", np.mean(rec_full[:n])))
    print("%-24s%10.4f" % ("仅码重建（本文泄露）", np.mean(rec_code[:n])))
    print("%-24s%10.4f" % ("随机", np.mean(rec_rand[:n])))

    # ---- 攻击 B：性别推断 ----
    attr_path = cfg.get("dataset", "path") + "_%d/user_attrs.json" % client_num
    if os.path.isfile(attr_path):
        import json
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        attrs = json.load(open(attr_path, encoding="utf-8"))
        y, idx = [], []
        if isinstance(attrs, dict) and "gender" in attrs and isinstance(attrs["gender"], list):
            col = attrs["gender"]
            for g in range(n_users):
                if g < len(col) and col[g] is not None:
                    y.append(col[g])
                    idx.append(g)
        else:
            for g in range(n_users):
                key = str(g)
                if key in attrs and isinstance(attrs[key], dict) and "gender" in attrs[key]:
                    y.append(attrs[key]["gender"])
                    idx.append(g)
        if len(set(y)) > 1 and len(y) > 50:
            y = np.array(y)
            print("")
            print("=== 攻击 B：性别推断（%d 个用户）===" % len(y))
            print("%-24s%12s" % ("特征", "5 折准确率"))
            for name, X in (("完整嵌入", X_full[idx]), ("仅码重建", X_code[idx])):
                clf = LogisticRegression(max_iter=1000)
                acc = cross_val_score(clf, X, y, cv=5).mean()
                print("%-24s%12.4f" % (name, acc))
            base = max(np.bincount(np.unique(y, return_inverse=True)[1])) / len(y)
            print("%-24s%12.4f" % ("多数类基线", base))
    else:
        print("")
        print("（未找到 user_attrs.json，跳过攻击 B）")


if __name__ == "__main__":
    main()
