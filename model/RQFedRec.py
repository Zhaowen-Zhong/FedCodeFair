"""FedCodeFair-B 客户端模型。

与 B 版 / 结构细节 的对应关系：
- 编码器 = MF（你指定的唯一豁免项，文档要求 LightGCN/LightGCN++）；
- 共享参数 θ = 物品码本 + 用户码本（H 级 RQ-VQ），每轮上传服务器加权聚合（R1/R10）；
- 个性化参数 φ = 用户码序列（元学习内循环快速适应）+ 本地 user embedding（不出本地）；
- 双通道邻居注入 + 码熵驱动的 α/β/γ 三路加权（R13/R14，MF 无层，故把 LightGCN++ 的
  "层组合权重"落到 self / behavior / semantic 三路聚合上）；
- Gumbel-Softmax 松弛 + 再量化（R15）；
- 双视图对比学习（R17）；
- 双层公平：输出层梯度缩放 + 表示层码分布正则（R18/R19）。
"""

import torch
import torch.nn.functional as F
from torch import nn

from .base import BasicModel


class RQFedRec(BasicModel):
    def __init__(self, config, dataset, num_users_global=None, user_offset=0):
        super().__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.config = config
        self.dataset = dataset
        self.user_offset = int(user_offset)
        self.num_users_global = int(num_users_global or dataset.user_num)
        self.__init_weight(config)

    # ------------------------------------------------------------------ 初始化
    def __init_weight(self, config):
        self.num_users_local = self.dataset.user_num
        self.num_users = self.num_users_local  # 兼容旧接口（本地用户数）
        self.num_items = self.dataset.item_num
        self.latent_dim = config.getint('latent_dim')
        self.weight_decay = config.getfloat('weight_decay', fallback=0.0)

        self.embedding_user = nn.Embedding(num_embeddings=self.num_users_global,
                                           embedding_dim=self.latent_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        self.embedding_item = nn.Embedding(num_embeddings=self.num_items,
                                           embedding_dim=self.latent_dim)
        nn.init.normal_(self.embedding_item.weight, std=0.1)

        self.f = nn.Sigmoid()
        self.BCEloss = nn.BCELoss()
        self.MSEloss = nn.MSELoss()

        # 语义邻居的注入位置：bias=加到用户表示（默认）; cl=只用于对比学习; none=不注入
        self.sem_inject_mode = config.get('sem_inject_mode', fallback='bias')
        # 语义邻居只在稀疏用户上注入（诊断结论：活跃用户上注入会掉点）
        self.sem_gate = config.getboolean('sem_gate', fallback=False)
        # 语义消息注入位置：out=只加到输出表示（旧做法）；
        # layer0=注入到第 0 层用户嵌入，随两跳传播扩散到邻居用户
        self.sem_inject_pos = config.get('sem_inject_pos', fallback='out')
        # 双通道 / 三路聚合相关
        self.beta0 = config.getfloat('beta0', fallback=1.0)   # 行为邻居基础权重
        self.gamma0 = config.getfloat('gamma0', fallback=1.0)  # 语义邻居基础权重
        self.nbr_scale = config.getfloat('nbr_scale', fallback=1.0)
        self.gcn_layers = config.getint('gcn_layers', fallback=2)
        self.median_degree = 1.0
        self.sem_bias = None      # (G, d) 语义邻居匿名嵌入
        self.beh_bias = None      # (G, d) 行为邻居匿名嵌入
        self.alpha = None         # (G,) 第 0 层（自身）权重
        self.beta = None          # (G,) 第 1 层（一跳聚合）权重
        self.gamma = None         # (G,) 第 2 层（两跳聚合）权重
        self.lam_beh = None       # (G,) 行为虚拟节点注入强度
        self.lam_sem = None       # (G,) 语义虚拟节点注入强度
        self.user_entropy = None  # (G,) 码分布熵，归一化到 [0,1]
        # 2026-12-20（芮老师反馈 #2）：True 时“算码”用不含邻居注入的 base 表示，
        # 用来断开“图→码→图”回流（诊断用，由 flalgorithm 按 code_gen_no_inject 设置）。
        self.code_gen_no_inject = False

        # 本地图（LightGCN++ 主干）：A 为对称归一化邻接，[n_local, N]
        self.hist = None
        self.A_w = None
        self.bucket_mix = None
        self._layer_cache = None
        self._cache_grad = False

        self.item_codebook = nn.ModuleList()
        self.distill_loss = getattr(self, 'distill_loss', 'mse')
        self.user_codebook = nn.ModuleList()

    def init_codebook(self, sid, cluster_num, user_cluster_num=64,
                      user_sid_length=None, init_user_codebook=None):
        """建立物品码本与用户码本。

        sid: 物品 SID（RQ-VQ over 预训练物品向量），[num_items, H]
        """
        self.sid_length = int(sid.shape[1])
        self.register_buffer('sid', sid.clone().long())
        self.sid = self.sid.to(self.device)
        self.cluster_num = int(cluster_num)

        self.item_codebook = nn.ModuleList()
        for _ in range(self.sid_length):
            codebook = nn.Embedding(num_embeddings=self.cluster_num,
                                    embedding_dim=self.latent_dim)
            nn.init.normal_(codebook.weight, std=0.1)
            self.item_codebook.append(codebook)

        self.user_sid_length = int(user_sid_length or self.sid_length)
        self.user_cluster_num = int(user_cluster_num)

        # Idea C: code-conditioned propagation weights (per level-1 code bucket)
        self.bucket_mix = nn.Embedding(num_embeddings=self.user_cluster_num, embedding_dim=3)
        nn.init.zeros_(self.bucket_mix.weight)
        self.user_codebook = nn.ModuleList()
        for level in range(self.user_sid_length):
            codebook = nn.Embedding(num_embeddings=self.user_cluster_num,
                                    embedding_dim=self.latent_dim)
            nn.init.normal_(codebook.weight, std=0.1)
            if init_user_codebook is not None:
                with torch.no_grad():
                    codebook.weight.copy_(init_user_codebook[level].to(codebook.weight.dtype))
            self.user_codebook.append(codebook)

        # φ：每个用户的码分配偏移（个性化参数），由元学习内循环更新、跨轮持久
        self.register_buffer('user_delta',
                             torch.zeros(self.num_users_local, self.user_sid_length,
                                         self.user_cluster_num))

    # 兼容旧名字：物品码本
    @property
    def codebook_embeddings(self):
        return self.item_codebook

    # ------------------------------------------------------------------ 物品侧
    def get_item_emb(self, item):
        item_emb = torch.sum(
            torch.stack([self.item_codebook[_](self.sid[item, _]) for _ in range(self.sid_length)]),
            dim=0)
        return item_emb

    def teacher_update(self):
        with torch.no_grad():
            all_items = torch.arange(self.num_items, device=self.device)
            student_items_emb = self.get_item_emb(all_items)
            self.embedding_item.weight.data = student_items_emb.clone().detach()

    # ------------------------------------------------------------------ 本地图（LightGCN++ 主干）
    def set_local_graph(self, trainset):
        """构建本地用户-物品图的对称归一化邻接矩阵 A。

        A[u, i] = 1 / sqrt(d_u * d_i)，只保留观测到的边。
        物品节点是全局共享的（物品表示由物品码本重建），所以传播只需要在用户侧做，
        不会产生跨客户端的物品表示分叉。
        """
        hist = torch.as_tensor(trainset, dtype=torch.float32, device=self.device)
        deg_u = hist.sum(dim=1, keepdim=True).clamp(min=1e-6)
        deg_i = hist.sum(dim=0, keepdim=True).clamp(min=1e-6)
        self.hist = hist / torch.sqrt(deg_u) / torch.sqrt(deg_i)
        self._layer_cache = None
        self._cache_grad = False

    def set_edge_reweight(self, alpha=5.0, beta=0.0):
        """想法 B：语义边剪枝。

        用"用户码重建向量"与"物品码重建向量"的方向一致性给交互边加权：
            w_ui = sigmoid(alpha * cos(u_tilde, i_tilde) + beta)
        再与对称归一化邻接相乘并重新归一化。作用是把"误点/噪声边"压下去，
        对稀疏用户尤其重要（他们的边更少，噪声占比更高）。
        整个过程只用码本，无额外通信。
        """
        if self.hist is None:
            return
        with torch.no_grad():
            codes = self.quantize_users().detach()
            H = codes.shape[1]
            du = sum(self.user_codebook[h](codes[:, h]) for h in range(H)) / H
            di = sum(self.item_codebook[h](self.sid[:, h]) for h in range(self.sid.shape[1]))
            di = di / self.sid.shape[1]
            du = F.normalize(du, dim=1)
            di = F.normalize(di, dim=1)
            agree = torch.matmul(du, di.t())                 # [n_local, n_items]
            w = torch.sigmoid(alpha * agree + beta)
            a = self.hist * w
            row = a.sum(dim=1, keepdim=True).clamp(min=1e-9)
            self.A_w = a / row
        self._layer_cache = None

    def clear_edge_reweight(self):
        self.A_w = None
        self._layer_cache = None

    def invalidate_layers(self):
        """保留接口：现在不做层缓存，调用是空操作（防止外部代码报错）。"""
        return None

    def _propagate(self):
        """用户侧 2 跳 LightGCN++ 传播，返回 (e1, e2)，形状均为 [n_local, d]。

        e1 = A @ E_item                —— 一跳：用户聚合交互过的物品
        e2 = A @ (A^T @ E_user)        —— 两跳：用户 → 物品 → 相邻用户

        注意：这里**不做跨前向的缓存**。teacher / VQ / 元学习是三次独立的反向，
        如果复用同一张计算图，第二次 backward 会报
        "Trying to backward through the graph a second time"。
        传播本身只有几次 [n_local, N] × [N, d] 的小矩阵乘，重算的代价可以忽略。
        """
        if self.hist is None:
            return None
        item_emb = self.embedding_item.weight
        A = self.A_w if self.A_w is not None else self.hist
        e1 = torch.matmul(A, item_emb)
        if self.gcn_layers >= 2:
            ar = torch.arange(self.num_users_local, device=self.device)
            gids_all = self.global_ids(ar)
            e0 = self.embedding_user(gids_all)
            if self.sem_inject_pos == 'layer0' and self.sem_bias is not None:
                e0 = e0 + self.lam_sem[gids_all].unsqueeze(1) * self.sem_bias[gids_all]
            e2 = torch.matmul(A, torch.matmul(self.hist.t(), e0))
        else:
            e2 = torch.zeros_like(e1)
        return e1, e2

    def _layer_weights(self, entropy):
        """码熵 -> 三个层权重 (α, β, γ)。

        文档 4.4 原话："高熵 → 邻居语义分散 → 增大 β 强调低度数邻居"。
        因此：
          - α（自身层）权重固定为 1，兴趣越集中越占优；
          - β（一跳邻居层）随熵上升，兴趣越分散越依赖邻居聚合；
          - γ（两跳层）取 0.5·熵，作为比 β 更弱的补充。
        最后 softmax 归一化。
        """
        ent = min(max(float(entropy), 0.0), 1.0)
        s = torch.tensor([1.0, ent, 0.5 * ent], device=self.device)
        return torch.softmax(s, dim=0)

    def _sparse_channel_weights(self, degree):
        """稀疏度 -> (λ_beh, λ_sem)。

        文档 4.1：稀疏用户行为邻居少，应该更依赖语义邻居；活跃用户相反。
        诊断结论：全局等权注入会让 Q3/Q4（活跃用户）掉点，而 Q1/Q2（稀疏）涨点。
        因此 sem_gate=True 时改成"只在稀疏用户上注入，且强度按 (1-ratio)^2 衰减"。
        """
        ratio = min(degree / max(self.median_degree, 1e-6), 1.0)
        lam_beh = self.nbr_scale * ratio
        if self.sem_gate and ratio >= 1.0:
            lam_sem = 0.0
        else:
            lam_sem = self.nbr_scale * (1.0 - ratio) ** 2
        return lam_beh, lam_sem

    def set_neighbor_bias(self, bias_dict, median_degree=1.0):
        """接收服务器下发的匿名邻居嵌入 + 本地算好的熵/度数，构建稠密权重。

        bias_dict: {global_uid: {'sem': tensor(d), 'beh': tensor(d), 'entropy': float, 'degree': int}}
        语义 / 行为邻居在这里作为**虚拟节点**注入本地图：它们不进入 A，而是在层组合之后
        以 λ 加权的方式加到用户表示上（等价于给用户接一个固定特征的虚拟邻居）。
        """
        self.median_degree = float(max(median_degree, 1e-6))
        G, d = self.num_users_global, self.latent_dim
        sem = torch.zeros(G, d, device=self.device)
        beh = torch.zeros(G, d, device=self.device)
        a = torch.full((G,), 1.0 / 3.0, device=self.device)
        b = torch.full((G,), 1.0 / 3.0, device=self.device)
        c = torch.full((G,), 1.0 / 3.0, device=self.device)
        lb = torch.zeros(G, device=self.device)
        ls = torch.zeros(G, device=self.device)
        ent_v = torch.zeros(G, device=self.device)
        c1 = torch.zeros(G, dtype=torch.long, device=self.device)

        for gid, item in bias_dict.items():
            gid = int(gid)
            if item.get('sem') is not None:
                sem[gid] = item['sem'].to(self.device)
            if item.get('beh') is not None:
                beh[gid] = item['beh'].to(self.device)
            e = float(item.get('entropy', 0.0))
            deg = float(item.get('degree', 1.0))
            ent_v[gid] = e
            w = self._layer_weights(e)
            a[gid], b[gid], c[gid] = w[0], w[1], w[2]
            _c1 = item.get('code', None)
            if _c1 is not None:
                c1[gid] = int(_c1)
            lb[gid], ls[gid] = self._sparse_channel_weights(deg)

        self.sem_bias, self.beh_bias = sem, beh
        self.alpha, self.beta, self.gamma = a, b, c
        self.lam_beh, self.lam_sem = lb, ls
        self.user_entropy = ent_v
        # 条件注入：只对"表示越不确定"（熵越高）的用户注入邻居
        if getattr(self, 'graph_gate_mode', 'none') == 'ent':
            med = torch.median(ent_v)
            keep = (ent_v >= med).float()
            ratio = float(getattr(self, 'graph_gate_ratio', 0.0))
            gate = ratio + (1.0 - ratio) * keep
            self.lam_sem = self.lam_sem * gate
        self.user_code1 = c1
        self.invalidate_layers()

    def clear_neighbor_bias(self):
        self.sem_bias = None
        self.beh_bias = None
        self.alpha = None
        self.beta = None
        self.gamma = None
        self.lam_beh = None
        self.lam_sem = None

    def _user_repr(self, users_local):
        """用户表示 = Σ_l w_l(码熵) · e^(l) + λ_beh·行为虚拟节点 + λ_sem·语义虚拟节点。"""
        users_local = users_local.long()
        gids = self.global_ids(users_local)
        if self.hist is None:
            out = self.embedding_user(gids)
        else:
            layers = self._propagate()
            e0 = self.embedding_user(gids)
            if layers is None:
                out = e0
            else:
                e1, e2 = layers
                if self.alpha is None:
                    # 还没有邻居信息时，三层等权（消融 w/o 图 时也走这里）
                    out = (e0 + e1[users_local] + e2[users_local]) / 3.0
                else:
                    a_, b_, c_ = self.alpha[gids], self.beta[gids], self.gamma[gids]
                    if self.bucket_mix is not None and getattr(self, 'user_code1', None) is not None:
                        base = torch.stack([a_, b_, c_], dim=1)
                        off = self.bucket_mix(self.user_code1[gids])
                        w = torch.softmax(torch.log(base + 1e-8) + off, dim=1)
                        a_, b_, c_ = w[:, 0], w[:, 1], w[:, 2]
                    out = (a_.unsqueeze(1) * e0
                           + b_.unsqueeze(1) * e1[users_local]
                           + c_.unsqueeze(1) * e2[users_local])

        if self.sem_bias is not None:
            out = out + self.lam_beh[gids].unsqueeze(1) * self.beh_bias[gids]
            # 语义邻居可以只走对比学习（sem_inject_mode=cl），不直接改打分用的表示
            if self.sem_inject_mode == 'bias' and self.sem_inject_pos == 'out':
                out = out + self.lam_sem[gids].unsqueeze(1) * self.sem_bias[gids]
        return out

    def global_ids(self, users):
        return users + self.user_offset

    def set_proto_targets(self, pos_coarse, pos_fine, neg):
        """接收服务器下发的"码桶原型"（只由码计算，不含任何用户嵌入）。

        pos_coarse[gid]: 该用户一级码桶的原型
        pos_fine[gid]:   该用户二级码桶的原型
        neg:             其他桶的原型，作为跨客户端负样本
        """
        self.proto_pos_c = pos_coarse
        self.proto_pos_f = pos_fine
        self.proto_neg = neg

    def proto_loss(self, users, tau=0.2):
        """多粒度码桶原型对比（想法 A）。

        动机（来自实验）：现有对比学习的负样本只来自同一客户端的少数用户，
        信息量极低；且 LightGCN 的邻居权重由范数决定，无法表达"与谁同群"。
        码桶原型由服务器用纯码计算，天然提供跨客户端的负样本与多粒度正样本。
        """
        if getattr(self, 'proto_pos_f', None) is None:
            return torch.zeros((), device=self.device)
        gids = self.global_ids(users)
        z = F.normalize(self._user_repr(users), dim=1)

        def infonce(pos):
            pos = F.normalize(pos, dim=1)
            neg = F.normalize(self.proto_neg, dim=1)
            logits = torch.matmul(z, torch.cat([pos, neg], 0).t()) / tau
            labels = torch.arange(z.size(0), device=z.device)
            return F.cross_entropy(logits, labels)

        return infonce(self.proto_pos_f[gids]) + 0.5 * infonce(self.proto_pos_c[gids])

    # ------------------------------------------------------------------ 损失
    def teacher_loss(self, users, items, label, weights=None):
        users_emb = self._user_repr(users)
        items_emb = self.embedding_item(items)
        scores = self.f(torch.sum(torch.mul(users_emb, items_emb), dim=1))
        if weights is None:
            return self.BCEloss(scores, label)
        per_sample = F.binary_cross_entropy(scores, label, reduction='none')
        return (per_sample * weights).mean()

    def per_sample_loss(self, users, items, label):
        users_emb = self._user_repr(users)
        items_emb = self.embedding_item(items)
        scores = self.f(torch.sum(torch.mul(users_emb, items_emb), dim=1))
        return F.binary_cross_entropy(scores, label, reduction='none')

    def student_loss(self, users, items, label):
        """物品表示蒸馏损失。

        distill_loss='mse'     : 原实现，逐元素均方误差（对齐幅度）
        distill_loss='cosine'  : 1 - 余弦相似度（只对齐方向，对尺度不敏感）
        方向对齐通常更适合"码重建"这种只保留相对关系的场景。
        """
        student_items_emb = self.get_item_emb(items)
        teacher_items_emb = self.embedding_item(items).detach()
        if getattr(self, 'distill_loss', 'mse') == 'cosine':
            s = torch.nn.functional.normalize(student_items_emb, dim=1)
            t_ = torch.nn.functional.normalize(teacher_items_emb, dim=1)
            return (1.0 - (s * t_).sum(dim=1)).mean()
        return self.MSEloss(teacher_items_emb, student_items_emb)

    def set_virtual_items(self, uid2items, max_m=5):
        """想法 J：把"同桶其他客户端喜欢的物品"作为虚拟正样本。

        uid2items: {local_user_id: [local_item_id, ...]}
        """
        U = self.num_users_local
        vi = torch.full((U, max_m), -1, dtype=torch.long, device=self.device)
        for u, items in uid2items.items():
            for j, it in enumerate(items[:max_m]):
                vi[int(u), j] = int(it)
        self.virtual_items = vi

    def virtual_loss(self, users, max_m=5):
        """对含虚拟正样本的用户计算 BPR 损失（其余用户不参与）。"""
        vi = getattr(self, 'virtual_items', None)
        if vi is None or vi.numel() == 0:
            return None
        uu = users.to(self.device)
        pos = vi[uu]                                  # [B, M]
        valid = pos >= 0
        if not bool(valid.any()):
            return None
        u_emb = self._user_repr(uu)                   # [B, d]
        p_emb = self.embedding_item(pos.clamp(min=0))  # [B, M, d]
        n_emb = self.embedding_item(torch.randint(0, self.num_items, (pos.shape[0], max_m),
                                                  device=self.device))
        pos_s = (u_emb.unsqueeze(1) * p_emb).sum(-1)
        neg_s = (u_emb.unsqueeze(1) * n_emb).sum(-1)
        diff = pos_s - neg_s
        loss = -torch.nn.functional.logsigmoid(diff)[valid].mean()
        return loss

    def getUsersRating(self, users, items):
        u = torch.tensor([int(users)], device=self.device)
        users_emb = self._user_repr(u)
        teacher_items_emb = self.embedding_item(items.to(self.device))
        return self.f(torch.matmul(users_emb, teacher_items_emb.t()))

    def _code_user_repr(self, users):
        """算码用的用户表示。

        默认与推荐表示完全一致（_user_repr）。当 ``code_gen_no_inject=True`` 时，临时
        屏蔽 sem_bias / beh_bias（等价于 sem_inject_mode='none' 对所有注入位置生效），
        让“用户码 / VQ 目标”不受到上一轮邻居注入的影响（回流诊断臂）。
        """
        if not getattr(self, 'code_gen_no_inject', False):
            return self._user_repr(users)
        saved_sem, saved_beh = self.sem_bias, self.beh_bias
        self.sem_bias = None
        self.beh_bias = None
        try:
            return self._user_repr(users)
        finally:
            self.sem_bias, self.beh_bias = saved_sem, saved_beh

    # ------------------------------------------------------------------ 用户侧 RQ-VQ
    @torch.no_grad()
    def quantize_users(self, users=None):
        """把（本地）用户表示逐级残差量化成用户码序列。

        注意：这里**只用纯量化**，不含元学习的那性化偏移 φ。
        码共现图的成员关系必须跨轮稳定，否则每轮 φ 一变、码就变，语义邻居跟着抖动，
        图上的所有结论都会被污染。φ 只用于推理适应（meta_adapt / adapt_user）。
        """
        if users is None:
            users = torch.arange(self.num_users_local, device=self.device)
        gids = self.global_ids(users).to(self.device)
        # 量化对象是"层组合后的用户表示"，与推荐时用的是同一个表示，语义才对得上
        residual = self._code_user_repr(users).detach()
        codes = []
        for h in range(self.user_sid_length):
            centers = self.user_codebook[h].weight.detach()
            idx = torch.cdist(residual, centers).argmin(dim=1)
            codes.append(idx)
            residual = residual - centers[idx]
        return torch.stack(codes, dim=1)

    def code_embedding(self, codes, lengths=None):
        """由用户码重建表示（服务器用它生成匿名邻居嵌入，避免下发原始 embedding）。"""
        codes = codes.long()
        n, H = codes.shape
        emb = torch.zeros(n, self.latent_dim, device=self.device)
        if lengths is None:
            lengths = torch.full((n,), H, device=self.device)
        for h in range(H):
            mask = lengths > h
            if mask.any():
                emb[mask] = emb[mask] + self.user_codebook[h](codes[mask, h])
        return emb

    def user_quant_loss(self, users=None):
        """用户码本的 VQ 目标（联邦 k-means 的本地一步）：量化误差 + 承诺误差。

        只有被本客户端用户命中的码中心会拿到梯度，聚合时再按命中数加权。
        """
        if users is None:
            users = torch.arange(self.num_users_local, device=self.device)
        # 量化目标必须和码分配用的是同一个表示（层组合 + 虚拟节点），否则码本对不上码
        residual = self._code_user_repr(users)
        loss = torch.zeros((), device=self.device)
        assign_counts = []
        for h in range(self.user_sid_length):
            centers = self.user_codebook[h].weight
            idx = torch.cdist(residual.detach(), centers.detach()).argmin(dim=1)
            q = centers[idx]
            loss = loss + F.mse_loss(residual, q.detach()) + 0.25 * F.mse_loss(residual.detach(), q)
            residual = residual - q.detach()
            counts = torch.bincount(idx, minlength=self.user_cluster_num).float()
            assign_counts.append(counts)
        return loss, assign_counts

    # ------------------------------------------------------------------ 对比学习
    def contrastive_loss(self, view1, view2, pos_mask=None, temperature=0.1):
        """多正样本 InfoNCE。

        view1: 结构增强视图（用户表示 + 双通道邻居偏置）
        view2: 语义相关视图（由码共现图召回的匿名邻居重建）
        pos_mask: [n, n] 0/1，默认为对角线（同一用户两视图互为正样本）。
        """
        v1 = F.normalize(view1, dim=1)
        v2 = F.normalize(view2, dim=1)
        logits = torch.matmul(v1, v2.T) / temperature
        if pos_mask is None:
            pos_mask = torch.eye(logits.shape[0], device=logits.device)
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_count = pos_mask.sum(dim=1).clamp(min=1.0)
        loss = -(log_prob * pos_mask).sum(dim=1) / pos_count
        return loss.mean()

    # ------------------------------------------------------------------ 元学习
    def meta_adapt(self, user_local, support_items, support_labels,
                   query_items, query_labels, steps=3, lr=0.01, temperature=1.0):
        """元学习内循环（B 版 4.3、结构细节（二））。

        θ = 用户码本（共享初始化，元梯度更新）
        φ = 该用户的码分配 logits 偏移（个性化，内循环快速适应）

        流程：支持集上对 φ 做 steps 步梯度下降 -> 查询集评估 ->
              对查询损失求 θ 的梯度（元梯度）-> 返回给服务器聚合。
        离散性处理：码分配先用 Gumbel-Softmax / softmax 松弛成概率分布，
        查询阶段结束后再 argmax 收紧，并把"松弛嵌入 vs 收紧嵌入"的差距作为
        再量化损失上报（回答文档疑问 5）。
        """
        H = self.user_sid_length
        K = self.user_cluster_num
        d = self.latent_dim
        # 用户表示用与推荐一致的那套（层组合 + 虚拟节点），但内循环只需要它对 θ 无关
        with torch.no_grad():
            u = self._user_repr(torch.tensor([int(user_local)], device=self.device)).detach()

        def build():
            """每次前向都重建计算图。

            内循环里 autograd.grad 会释放该次前向的图；若把 centers/logits 建在循环外，
            第二次迭代就会报 "Trying to backward through the graph a second time"。
            """
            c = torch.stack([cb.weight for cb in self.user_codebook])   # [H, K, d]
            lg = self._code_logits(u, c).squeeze(0)                    # [H, K]，对 θ 可导
            return lg, c

        # φ 从上一轮的结果继续（个性化参数跨轮持久），而不是每轮从零开始
        delta = self.user_delta[int(user_local)].clone().requires_grad_(True)

        s_emb = self.embedding_item(support_items)
        s_y = support_labels
        for _ in range(steps):
            logits, centers = build()
            p = F.softmax((logits + delta) / temperature, dim=-1)
            code_emb = torch.einsum('hk,hkd->d', p, centers)            # [d]
            scores = self.f(torch.sum(s_emb * code_emb, dim=1))
            loss = self.BCEloss(scores, s_y)
            g, = torch.autograd.grad(loss, delta, create_graph=False)
            delta = (delta - lr * g).detach().requires_grad_(True)

        # 查询集评估（保留对 θ 的梯度）
        logits, centers = build()
        p = F.softmax((logits + delta) / temperature, dim=-1)
        soft_emb = torch.einsum('hk,hkd->d', p, centers)

        q_emb = self.embedding_item(query_items)
        q_scores = self.f(torch.sum(q_emb * soft_emb, dim=1))
        meta_loss = self.BCEloss(q_scores, query_labels)

        # 收紧：argmax 取码（TOP-1）
        hard_codes = logits.detach().argmax(dim=-1)
        hard_emb = torch.sum(
            torch.stack([centers.detach()[h, hard_codes[h]] for h in range(H)]), dim=0)
        requant_err = F.mse_loss(soft_emb.detach(), hard_emb)

        # φ 持久化（夹紧防止内循环把偏移推到极端）
        with torch.no_grad():
            self.user_delta[int(user_local)] = delta.detach().clamp_(-4.0, 4.0)

        return {
            'meta_loss': meta_loss,
            'requant_err': float(requant_err),
            'codes': hard_codes,
            'params': [c.weight for c in self.user_codebook],
        }

    @staticmethod
    def meta_grads(meta_out):
        """从 meta_adapt 的返回值提取元梯度（对用户码本每一级）。"""
        return torch.autograd.grad(
            meta_out['meta_loss'], meta_out['params'],
            retain_graph=False, allow_unused=True)

    def _code_logits(self, base, centers):
        """把「负距离」标准化成可用的码分配 logits。

        直接用 -cdist 当 logits 时，用户表示与码中心的距离通常在 10~20，
        softmax 会饱和成 one-hot，梯度几乎为 0 —— 元学习和冷启动适应都会退化成空操作
        （表现为 1 步与 5 步结果完全相同）。这里按每个用户自己的距离分布做标准化：
        最近的码 logit 记 0，其余按标准差摊开，保证 softmax 有梯度。
        """
        H, K, d = centers.shape
        flat = centers.reshape(H * K, d)
        dist = torch.cdist(base, flat).reshape(base.shape[0], H, K)
        dmin = dist.min(dim=2, keepdim=True).values
        scale = dist.std(dim=2, keepdim=True).clamp(min=1e-6)
        return -(dist - dmin) / scale

    def adapt_user(self, user_local, items, steps=3, lr=0.01, temperature=1.0, base_vec=None):
        """R21 冷启动：只给少量支持交互，用内循环快速适应。

        关键修复：排序**必须**基于用户训练好的表示，只把"适应产生的增量"叠加上去。
        之前直接返回码本重建向量，等于丢掉了用户的全部个性化信息，Recall 会掉到 0.001。
        """
        centers = torch.stack([c.weight for c in self.user_codebook]).detach()
        H, K, d = centers.shape
        with torch.no_grad():
            if base_vec is not None:
                base = base_vec.detach()
            else:
                base = self._user_repr(torch.tensor([int(user_local)], device=self.device)).detach()

        flat = centers.reshape(H * K, d)
        logits = self._code_logits(base, centers).squeeze(0)
        delta = torch.zeros_like(logits, requires_grad=True)
        p0 = F.softmax(logits / temperature, dim=-1)
        soft0 = torch.einsum('hk,hkd->d', p0, centers)

        item_emb = self.embedding_item(items).detach()
        y = torch.ones(len(items), device=self.device)
        for _ in range(steps):
            p = F.softmax((logits + delta) / temperature, dim=-1)
            code_emb = torch.einsum('hk,hkd->d', p, centers)
            scores = self.f(torch.sum(item_emb * code_emb, dim=1))
            loss = self.BCEloss(scores, y)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta - lr * g).detach().requires_grad_(True)

        p = F.softmax((logits + delta) / temperature, dim=-1)
        soft = torch.einsum('hk,hkd->d', p, centers)
        return (base + (soft - soft0)).detach()

    # ------------------------------------------------------------------ 公平性
    def fairness_representation(self, codes, groups, num_codes=None):
        """表示层公平（硬码版，用于日志/统计，对参数不可导）。"""
        from utils.fairness import group_js_loss
        return group_js_loss(codes, groups, num_codes or self.user_cluster_num)

    def fairness_representation_soft(self, users, groups, temperature=1.0):
        """表示层公平（软分配版，可导，用于训练）。

        离散码不可导，这里用 softmax(-距离/τ) 作为码分配的松弛概率：
        对每个码级 h，统计各群体在该级上的软分布，最小化组间 JS、最大化组内熵。
        这样"防止某个群体在码空间坍缩"的约束才能真正进到梯度里。
        """
        u = self._user_repr(users)                         # [B, d]，与推荐 / 量化用的表示一致
        js_terms, ent_terms = [], []
        for h in range(self.user_sid_length):
            centers = self.user_codebook[h].weight        # [K, d]
            dist = torch.cdist(u, centers)                # [B, K]
            p = torch.softmax(-dist / temperature, dim=1)
            p_all = p.mean(dim=0)
            for g in torch.unique(groups):
                mask = groups == g
                if int(mask.sum()) < 2:
                    continue
                p_g = p[mask].mean(dim=0)
                m = 0.5 * (p_g + p_all)
                js = 0.5 * ((p_g * torch.log((p_g + 1e-8) / (m + 1e-8))).sum()
                            + (p_all * torch.log((p_all + 1e-8) / (m + 1e-8))).sum())
                js_terms.append(js)
                ent_terms.append(-(p_g * torch.log(p_g + 1e-8)).sum())

        if not js_terms:
            return torch.zeros((), device=self.device)
        js = torch.stack(js_terms).mean()
        ent = torch.stack(ent_terms).mean()
        return js - 0.1 * ent
