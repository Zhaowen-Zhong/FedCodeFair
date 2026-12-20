"""码共现图（code co-occurrence graph）相关实现。

本模块是论文的核心创新部分，独立于联邦训练主流程，便于单独阅读与复用：

  * ``_codes_for_graph``            构造用于建图的用户码；可做"跨级补全"（稀疏用户的高阶码
                                    用同群条件众数替换），对应论文中的码补全机制。
  * ``build_code_cooccurrence_graph``  共享前缀分桶 + 逐级回退 + 粗一级二级跳，
                                    对应论文的"码共现图"结构。
  * ``_build_graph_by_center``      用码本中心的余弦相似度召回邻居（另一种召回方式）。

三者都只使用"码"与"码本"，服务器不接触任何用户嵌入。
"""

import numpy as np
import torch


class CodeGraphMixin(object):
    def _build_graph_by_center(self):
        """用"码本中心的余弦相似度"召回语义邻居。

        与前缀精确匹配相比，这里用到码本的几何结构：两个用户即使没有共享同一个码，
        只要各自码对应中心的方向接近，也会被判为邻居，因此召回更细。
        整个过程只用码和码本，服务器仍然不接触任何用户嵌入。
        """
        src = self._codes_for_graph()
        gid_codes = {}
        for i in range(self.client_num):
            for uid, codes in self.client_user_codes[i].items():
                gid = self.user_offset[i] + uid
                gid_codes[gid] = src.get(gid, codes)

        centers = [cb.weight.detach().cpu().numpy().astype(np.float32)
                   for cb in self.server_model.user_codebook]
        H = len(centers)
        dim = centers[0].shape[1]
        n_users = max(gid_codes) + 1

        vecs = np.zeros((n_users, dim), dtype=np.float32)
        for gid, codes in gid_codes.items():
            L = min(H, len(codes))
            acc = np.zeros(dim, dtype=np.float32)
            for h in range(L):
                acc += centers[h][int(codes[h])]
            vecs[gid] = acc / max(L, 1)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)

        sim = vecs @ vecs.T
        np.fill_diagonal(sim, -2.0)

        k = int(min(2 * self.max_neighbors, max(n_users - 1, 1)))
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]

        first, second, n1, n2, isolated = {}, {}, 0, 0, 0
        for gid in gid_codes:
            order = part[gid][np.argsort(-sim[gid, part[gid]])]
            first[gid] = [int(x) for x in order[:self.max_neighbors]]
            second[gid] = [int(x) for x in order[self.max_neighbors:k]]
            n1 += len(first[gid])
            n2 += len(second[gid])
            if not first[gid]:
                isolated += 1

        self.semantic_neighbors = []
        for i in range(self.client_num):
            d = {}
            for uid in self.client_user_codes[i]:
                gid = self.user_offset[i] + uid
                d[uid] = {'first': first.get(gid, []), 'second': second.get(gid, [])}
            self.semantic_neighbors.append(d)

        total = max(len(gid_codes), 1)
        self.graph_stats = {
            'avg_first': n1 / total,
            'avg_second': n2 / total,
            'isolated_ratio': isolated / total,
            'num_buckets': n_users,
            'largest_bucket': 0,
        }
        self.logger.info(
            f"Code graph (center-similarity): avg 1-hop {n1 / total:.2f}, "
            f"avg 2-hop {n2 / total:.2f}, isolated {isolated / total:.1%}")

    def _build_graph_by_jaccard(self):
        """2026-12-20（芮老师反馈 #2）：训练集 Jaccard kNN 近邻图 —— 仅作离线诊断。

        不是隐私保护方法，也不进论文：它直接读各客户端 trainset 算 user-user Jaccard
        ``|I_u ∩ I_v| / |I_u ∪ I_v|``，用来回答“图源/召回不行”还是“注入方式不行”。

        除邻居来源外其它都对齐码图：1-hop = 相似度>0 的 top-k（k=max_neighbors），
        2-hop = 接下来的 top-k；之后仍走同一个 compute_neighbor_bias（gid_emb 重建、
        1.0/0.5 权重、同样的 λ_sem 注入公式）。
        """
        n_users = int(self.num_users_global)
        rows, cols, item_dim = [], [], 0
        for i in range(self.client_num):
            ts = self.dataset_list[i].trainset
            r, c = np.nonzero(ts > 0)
            rows.append(r + int(self.user_offset[i]))
            cols.append(c)
            item_dim = max(item_dim, int(ts.shape[1]))
        rows = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        cols = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)

        try:
            from scipy import sparse
            X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                  shape=(n_users, item_dim))
            deg = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
            inter = np.asarray((X @ X.T).todense(), dtype=np.float32)
        except Exception:
            X = np.zeros((n_users, item_dim), dtype=np.float32)
            X[rows, cols] = 1.0
            deg = X.sum(axis=1)
            inter = X @ X.T
        den = deg[:, None] + deg[None, :] - inter
        sim = inter / np.maximum(den, 1e-9)
        np.fill_diagonal(sim, -1.0)

        k = int(min(self.max_neighbors, max(n_users - 1, 1)))
        total = int(min(2 * k, max(n_users - 1, 1)))
        first, second = {}, {}
        n1 = n2 = isolated = 0
        for gid in range(n_users):
            row = sim[gid]
            cand = np.argpartition(-row, total - 1)[:total]
            cand = cand[np.argsort(-row[cand])]
            cand = cand[row[cand] > 0]
            f_ = [int(x) for x in cand[:k]]
            s_ = [int(x) for x in cand[k:2 * k]]
            first[gid] = f_
            second[gid] = s_
            n1 += len(f_)
            n2 += len(s_)
            if not f_:
                isolated += 1

        self.semantic_neighbors = []
        for i in range(self.client_num):
            d = {}
            for uid in self.client_user_codes[i]:
                gid = int(self.user_offset[i]) + uid
                d[uid] = {'first': first.get(gid, []), 'second': second.get(gid, [])}
            self.semantic_neighbors.append(d)

        total_u = max(n_users, 1)
        self.graph_stats = {
            'avg_first': n1 / total_u,
            'avg_second': n2 / total_u,
            'isolated_ratio': isolated / total_u,
            'num_buckets': 0,
            'largest_bucket': 0,
        }
        self.logger.info(
            f"Jaccard kNN graph (offline diagnostic only): avg 1-hop {n1 / total_u:.2f}, "
            f"avg 2-hop {n2 / total_u:.2f}, isolated {isolated / total_u:.1%}")

    def build_code_cooccurrence_graph(self):
        """R2：按码级分层的用户-码二部图，共享前缀判语义邻居，并做多级跳转。

        层级怎么用：
          - 第 h 级码是 h-1 级残差上的细化，所以"共享前缀长度"就是语义亲密度；
          - 1 跳（细）：共享 `min(sem_threshold, H_u)` 级前缀，即最细的、有意义的语义簇；
          - 2 跳（粗）：共享 `1 跳层级 - 1` 级前缀，即更粗一层的语义簇，剔除自己与 1 跳成员。
            这正是文档"多级跳转 / 从码邻居对应的其他用户聚合"：由细到粗逐层扩圈。

        高隐私用户（H_u 小）和细粒度下孤立用户：逐级回退，直到找到邻居为止，
        避免 40% 的高隐私用户被完全孤立。
        """
        if getattr(self, 'graph_retrieval', 'prefix') == 'center':
            self._build_graph_by_center()
            return
        if getattr(self, 'graph_retrieval', 'prefix') == 'jaccard':
            self._build_graph_by_jaccard()
            return

        gid_codes, buckets = {}, {}
        src = self._codes_for_graph()
        for i in range(self.client_num):
            for uid, codes in self.client_user_codes[i].items():
                gid = self.user_offset[i] + uid
                gid_codes[gid] = src.get(gid, codes)
                for lv in range(1, len(codes) + 1):
                    buckets.setdefault((lv, tuple(int(c) for c in codes[:lv])), []).append(gid)

        first, second = {}, {}
        n1 = n2 = isolated = 0

        for gid, codes in gid_codes.items():
            level = min(self.sem_threshold, len(codes))

            # ---- 1 跳：细粒度，逐级回退 ----
            cand, used_level = [], level
            while used_level >= 1 and not cand:
                key = (used_level, tuple(int(c) for c in codes[:used_level]))
                cand = [g for g in buckets.get(key, []) if g != gid]
                if len(cand) > self.max_neighbors:
                    rng = np.random.default_rng(gid * 131 + used_level)
                    cand = list(rng.choice(cand, self.max_neighbors, replace=False))
                if not cand:
                    used_level -= 1
            first[gid] = cand
            n1 += len(cand)
            if not cand:
                isolated += 1

            # ---- 2 跳：粗一级前缀，去掉自己与 1 跳 ----
            coarser = []
            if used_level > 1:
                key = (used_level - 1, tuple(int(c) for c in codes[:used_level - 1]))
                first_set = set(cand)
                coarser = [g for g in buckets.get(key, []) if g != gid and g not in first_set]
                if len(coarser) > self.max_neighbors:
                    rng = np.random.default_rng(gid * 977 + used_level)
                    coarser = list(rng.choice(coarser, self.max_neighbors, replace=False))
            second[gid] = coarser
            n2 += len(coarser)

        self.semantic_neighbors = []
        for i in range(self.client_num):
            d = {}
            for uid in self.client_user_codes[i]:
                gid = self.user_offset[i] + uid
                d[uid] = {'first': first.get(gid, []), 'second': second.get(gid, [])}
            self.semantic_neighbors.append(d)

        total = max(len(gid_codes), 1)
        self.graph_stats = {
            'avg_first': n1 / total,
            'avg_second': n2 / total,
            'isolated_ratio': isolated / total,
            'num_buckets': len(buckets),
            'largest_bucket': max((len(v) for v in buckets.values()), default=0),
            # 2026-12-18 fix: 原 largest_bucket 把 lv=1/2/3 的桶混在一起取 max（永远是第 1 级大桶）；
            # 现在按层级分别统计（日志里也用 by_level）。
            'largest_bucket_by_level': {
                lv_: max((len(v) for (k_lv, _k), v in buckets.items() if k_lv == lv_), default=0)
                for lv_ in range(1, self.user_sid_length + 1)},
        }
        self.logger.info(
            f"Code co-occurrence graph: avg 1-hop {n1 / total:.2f}, avg 2-hop {n2 / total:.2f}, "
            f"isolated {isolated / total:.1%}, buckets {len(buckets)} "
            f"(largest {self.graph_stats['largest_bucket']}, by_level {self.graph_stats['largest_bucket_by_level']})")

    def _codes_for_graph(self):
        """返回用于建图的用户码；若启用想法 D，则对稀疏用户做跨级补全。

        动机（来自实验）：稀疏用户的高阶码本质上是噪声，导致他们建不出可靠的语义邻居。
        服务器已经掌握全部用户的码，可以统计 P(q_h | q_1)（跨级条件分布，纯码统计），
        对度数低于中位数的用户，用条件众数替代其高阶码。
        """
        raw = {}
        for i in range(self.client_num):
            for uid, codes in self.client_user_codes[i].items():
                raw[self.user_offset[i] + uid] = list(codes)

        if not self.use_code_complete:
            return raw

        deg = {}
        for i in range(self.client_num):
            ds = self.dataset_list[i]
            for uid in range(ds.user_num):
                deg[self.user_offset[i] + uid] = int(ds.trainset[uid].sum())
        if not deg:
            return raw
        med = float(np.median(list(deg.values())))

        H = max(len(c) for c in raw.values())
        # 统计 P(q_h | q_1) 的条件众数
        mode = {}
        for h in range(2, H + 1):
            table = {}
            for gid, c in raw.items():
                if len(c) < h:
                    continue
                table.setdefault(int(c[0]), {})
                table[int(c[0])][int(c[h - 1])] = table[int(c[0])].get(int(c[h - 1]), 0) + 1
            mode[h] = {k: max(v.items(), key=lambda kv: kv[1])[0] for k, v in table.items()}

        out = {}
        n_fixed = 0
        for gid, c in raw.items():
            c2 = list(c)
            if deg.get(gid, 0) < med:
                for h in range(2, H + 1):
                    if len(c2) >= h and h in mode and int(c2[0]) in mode[h]:
                        new = mode[h][int(c2[0])]
                        if new != int(c2[h - 1]):
                            c2[h - 1] = new
                            n_fixed += 1
            out[gid] = c2
        self.logger.info(
            f"[complete] 稀疏用户跨级补全：中位度数 {med:.0f}，修正 {n_fixed} 个码位")
        return out
