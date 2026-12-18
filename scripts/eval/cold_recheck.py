#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冷启动 cold_lr 扫描重评（不重训）：
加载 mlcs82_{graph,global,none} 的 best_model，在多个 cold_lr 下重算 1/3/5 步冷用户 Recall@10。
用法：python cold_recheck.py <run_name>
"""
import configparser
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, '.')
from utils.utils import get_split_dataset, custom_topk  # noqa: E402
from utils.metric import calculate_all  # noqa: E402

K = 10
LRS = [0.5, 0.05, 0.01]
STEPS = (1, 5)


def load_model(bdir, i):
    m = torch.load(os.path.join(bdir, 'best_client_model_%d.pth' % i),
                   map_location='cpu', weights_only=False)
    m.eval()
    m.device = torch.device('cpu')
    for attr, val in (('A_w', None), ('distill_loss', 'mse'), ('bucket_mix', None),
                      ('user_code1', None), ('proto_pos_f', None), ('proto_pos_c', None),
                      ('proto_neg', None)):
        if not hasattr(m, attr):
            setattr(m, attr, val)
    return m


def main():
    run = sys.argv[1]
    cfgp = 'log/FedCodeFair/%s/config.ini' % run
    cfg = configparser.ConfigParser()
    cfg.read(cfgp, encoding='utf-8')
    client_num = cfg.getint('dataset', 'client_num')
    seed = cfg.getint('exp', 'random_seed')
    strat = cfg.get('train', 'cold_init', fallback='none')
    temp = cfg.getfloat('train', 'meta_temperature', fallback=1.0)
    ds_list = get_split_dataset(cfg['dataset'], client_num)
    # 复刻 make_cold_users（同 seed、同客户端顺序）
    rng = np.random.default_rng(seed)
    for ds in ds_list:
        n_cold = max(1, int(ds.user_num * 0.4))
        cold = rng.choice(ds.user_num, size=n_cold, replace=False)
        ds.cold_users = set(int(u) for u in cold)
        ds.cold_support = {int(u): np.nonzero(ds.trainset[u])[0].copy() for u in cold}
        ds.trainset[cold, :] = 0
    bdir = os.path.join('log', 'FedCodeFair', run, 'best_model')
    models = [load_model(bdir, i) for i in range(client_num)]
    print('run=%s strat=%s temp=%s' % (run, strat, temp), flush=True)

    out = []
    for lr in LRS:
        for steps in STEPS:
            labels, preds = [], []
            for i, ds in enumerate(ds_list):
                model = models[i]
                for uid in sorted(ds.cold_users):
                    support = ds.cold_support.get(uid)
                    if support is None or len(support) < 2:
                        continue
                    with torch.no_grad():
                        base_vec = None
                        if strat == 'global':
                            ar = torch.arange(model.num_users_local)
                            base_vec = model._user_repr(ar).mean(dim=0, keepdim=True)
                    # 注意：adapt_user 内有 autograd.grad（对 delta 求导），不能包在 no_grad 里
                    emb = model.adapt_user(
                        uid, torch.tensor(support, dtype=torch.long),
                        steps=steps, lr=lr, temperature=temp, base_vec=base_vec)
                    emb = emb.reshape(-1)
                    with torch.no_grad():
                        scores = model.f(torch.matmul(emb, model.embedding_item.weight.t()))
                        scores[torch.tensor(support, dtype=torch.long)] = -1.0
                        preds.append(custom_topk(scores, k=K)[1].numpy())
                    labels.append(ds.testlabel[uid])
            _, recalls, _, _, ndcgs = calculate_all(labels, preds, [K])
            rec = float(recalls[0]); nd = float(ndcgs[0])
            out.append({'run': run, 'lr': lr, 'steps': steps, 'recall': rec, 'ndcg': nd, 'n': len(labels)})
            print('%-14s lr=%-5s steps=%d  R@10=%.4f  NDCG=%.4f (n=%d)' % (run, lr, steps, rec, nd, len(labels)), flush=True)
    json.dump(out, open('/root/cold_recheck_%s.json' % run, 'w'), ensure_ascii=False, indent=1)
    print('DONE', run, flush=True)


if __name__ == '__main__':
    main()
