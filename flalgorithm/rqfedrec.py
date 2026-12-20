"""FedCodeFair-B 的联邦编排层（服务器 + 客户端）。

一轮的完整流程（对应 B 版 3.2 与结构细节（1)(2)(3)）：

服务器广播：全局码本（物品码本 + 用户码本）、物品 SID、匿名邻居嵌入
客户端：
  1. 本地 MF 编码，得到用户 / 物品表示
  2. 用户表示 RQ-VQ 量化成 H 级用户码（R10）
  3. 上传：用户码序列（前 H_u 级）+ 本地码本 + 新增物品的加密 ID + LDP 加噪的元梯度
  4. 元学习内循环：支持集 k 步适应、查询集评估、元梯度（R15/R16）
  5. 双通道注入（行为 + 语义）+ 码熵驱动的 α/β/γ（R13/R14）
  6. 双视图对比学习（R17）
  7. 双层公平（R18/R19）、码级隐私（R12）
服务器：
  1. 码分布 KL 异常检测 + 剔恶（R6）
  2. 码本簇对齐 + 加权聚合（R1）
  3. Trimmed-Mean 鲁棒聚合（R3）
  4. 元梯度聚合 + 外循环更新全局码本（R7）
  5. 码共现图（按码级分层、前缀匹配）→ 语义邻居（R2）
  6. 加密物品 ID 匹配 → 行为邻居（R5）
  7. 用码重建匿名邻居嵌入并广播（R4/R8）
"""

import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.logger import *
from utils.metric import *
from utils.utils import *
from utils.privacy import encrypt_ids, ldp_noise
from utils.fairness import output_fair_weights
from flalgorithm.code_graph import CodeGraphMixin
from flalgorithm.code_align import remap_user_codes, order_is_identity


class RQFedRec(CodeGraphMixin):
    def __init__(self, config):
        self.build_logger(config)

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.logger.info(f"Use device: {self.device}")

        self.build_dataset(config)
        self.build_model(config)
        self.build_global_config(config)

    # ------------------------------------------------------------------ 基础设施
    def build_logger(self, config):
        exp_name = config.get("exp", "name")
        exp_output = config.get("exp", "output")
        self.logger, self.exp_save_name = logger(exp_name, exp_output)
        self.logger.info(f"logger is saved in: {self.exp_save_name}")
        set_seeds(config.getint("exp", "random_seed"))
        with open(self.exp_save_name + '/config.ini', 'w') as configfile:
            config.write(configfile)
        self.client_model_path = self.exp_save_name + '/clients/'
        os.mkdir(self.client_model_path)

    # ------------------------------------------------------------------ 数据
    def build_dataset(self, config):
        dataset_dict = config['dataset']
        batch_size = config.getint("train", "batch_size")

        self.client_num = config.getint("dataset", "client_num")
        self.cluster_num = config.getint("train", "cluster_num")           # 物品码本大小 K
        self.sid_length = config.getint("model", "sid_length")             # 物品码级数 H
        self.user_cluster_num = config.getint("train", "user_cluster_num", fallback=64)  # 用户码本 K_u
        self.user_sid_length = config.getint("model", "user_sid_length", fallback=self.sid_length)
        self.initial_sid = config.get("train", "initial_sid", fallback="semantic")

        self.dataset_list = get_split_dataset(dataset_dict, self.client_num)
        self.loader_list = [DataLoader(dataset, batch_size=batch_size, num_workers=0, shuffle=True)
                            for dataset in self.dataset_list]

        # 全局用户 ID 映射：客户端 i 覆盖 [user_offset[i], user_offset[i] + n_i)
        self.user_offset = [d.user_offset for d in self.dataset_list]
        self.num_users_global = sum(d.user_num for d in self.dataset_list)
        self.logger.info(f"Global user id map built: {self.num_users_global} users over {self.client_num} clients")

        self.generate_codebook(dataset_dict)
        self.load_user_attrs(dataset_dict)
        self.make_cold_users(config)

    def make_cold_users(self, config):
        """R21 冷启动协议：留出一部分用户完全不参与训练，只用少量交互做适应。

        之前的做法是"用户照常训练、再拿最后 20% 交互当新数据"，那些交互其实模型已经见过，
        测出来的不是冷启动能力。现在改为真正的用户级留出：train 行清零，support 另存。
        """
        import scipy.sparse as sp
        self.cold_user_ratio = config.getfloat("train", "cold_user_ratio", fallback=0.0)
        self.cold_steps = config.getint("train", "cold_steps", fallback=5)
        if self.cold_user_ratio <= 0:
            return
        rng = np.random.default_rng(config.getint("exp", "random_seed"))
        n_total = 0
        for ds in self.dataset_list:
            n_cold = max(1, int(ds.user_num * self.cold_user_ratio))
            cold = rng.choice(ds.user_num, size=n_cold, replace=False)
            ds.cold_users = set(int(u) for u in cold)
            ds.cold_support = {int(u): np.nonzero(ds.trainset[u])[0].copy() for u in cold}
            ds.trainset[cold, :] = 0
            ds.sp_trainset = sp.csr_matrix(ds.trainset)
            ds.sample()
            n_total += n_cold
        self.logger.info(f"冷启动协议：留出 {n_total} 个用户不参与训练（ratio={self.cold_user_ratio}）")

    def fit_codebook(self, residual):
        size_min = min(len(residual) // (self.cluster_num * 2), 50)
        size_max = size_min * 4

        try:
            from k_means_constrained import KMeansConstrained
            clf = KMeansConstrained(n_clusters=self.cluster_num, size_min=size_min, size_max=size_max,
                                    max_iter=10, n_init=10, n_jobs=1, verbose=False, random_state=42)
            clf.fit(residual)
            return clf.labels_, clf.cluster_centers_
        except ImportError:
            try:
                # 无 k_means_constrained 时退化为标准 k-means
                from sklearn.cluster import KMeans
                clf = KMeans(n_clusters=self.cluster_num, max_iter=10, n_init=10, random_state=42)
                clf.fit(residual)
                return clf.labels_, clf.cluster_centers_
            except ImportError:
                return self._numpy_kmeans(residual)

    def _numpy_kmeans(self, residual, iters=10):
        """纯 numpy k-means 兜底（本地无 sklearn 时也能跑通）。"""
        rng = np.random.default_rng(42)
        x = np.asarray(residual, dtype=np.float32)
        n = len(x)
        k = min(self.cluster_num, n)
        centers = x[rng.choice(n, size=k, replace=False)].copy()
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(iters):
            d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            labels = d.argmin(1)
            for j in range(k):
                m = labels == j
                if m.any():
                    centers[j] = x[m].mean(0)
        return labels, centers

    def generate_codebook(self, dataset_dict):
        dataset_path = dataset_dict['path'] + f'_{self.client_num}/'
        residual = np.load(dataset_path + 'item_embeddings.npy').copy()

        if self.initial_sid == "random":
            rng = np.random.default_rng(42)
            self.sids = torch.tensor(
                rng.integers(0, self.cluster_num, size=(len(residual), self.sid_length)), dtype=torch.long)
            return

        sid = []
        for _ in range(self.sid_length):
            labels, cluster_centers = self.fit_codebook(residual)
            sid.append(labels)
            residual = residual - cluster_centers[labels]
        self.sids = torch.tensor(np.column_stack(sid), dtype=torch.long)

    def load_user_attrs(self, dataset_dict):
        """载入敏感属性（只用于评测，绝不进入模型 / 上传张量）。"""
        path = dataset_dict['path'] + f'_{self.client_num}/user_attrs.json'
        self.user_attrs = None
        if not os.path.exists(path):
            self.logger.info(f"{path} 不存在，群体公平指标将跳过")
            return
        import json
        with open(path, 'r', encoding='utf-8') as f:
            attrs = json.load(f)
        self.user_attrs = attrs
        self.logger.info(f"载入敏感属性: {list(attrs.keys())}")

    # ------------------------------------------------------------------ 模型
    def build_model(self, config):
        model_dict = config['model']
        self.latent_dim = config.getint("model", "latent_dim")
        self.early_stop_num = config.getint("train", "early_stop_num")
        self.lr = config.getfloat("train", "lr")
        self.weight_decay = config.getfloat("train", "weight_decay")

        # 元学习
        self.meta_lr = config.getfloat("train", "meta_lr", fallback=0.01)              # 内循环 lr
        self.meta_steps = config.getint("train", "meta_steps", fallback=3)
        self.meta_outer_lr = config.getfloat("train", "meta_outer_lr", fallback=0.01)  # 外循环（元梯度）
        self.meta_temperature = config.getfloat("train", "meta_temperature", fallback=1.0)
        self.meta_support_size = config.getint("train", "meta_support_size", fallback=5)
        self.meta_interval = config.getint("train", "meta_interval", fallback=1)
        self.meta_upload_interval = config.getint("train", "meta_upload_interval", fallback=5)

        # 码本同步节奏：结构细节（一)(3) 明确"用户上传的是码序列，而非码本"，
        # 所以码本只在预热期与周期性对齐时上传，稳态阶段只传码序列 + 周期性元梯度。
        self.codebook_warmup = config.getint("train", "codebook_warmup", fallback=5)
        self.codebook_sync_interval = config.getint("train", "codebook_sync_interval", fallback=20)

        # 码共现图 / 双通道
        self.sem_threshold = config.getint("train", "sem_threshold", fallback=2)
        # 语义邻居聚合方式：mean=邻居表示直接平均（旧）；code=码节点级聚合（每级取邻居众数码的中心）；
        # code_delta=只注入"邻居众数码与自身码不同"的那一级的差值方向
        self.sem_agg_mode = config.get("train", "sem_agg_mode", fallback="mean")
        # 邻居召回方式：prefix=共享前缀精确匹配（旧）；center=用码本中心的余弦相似度召回
        self.graph_retrieval = config.get('train', 'graph_retrieval', fallback='prefix')
        # 想法 A：多粒度码桶原型对比
        self.use_proto_cl = config.getboolean('train', 'use_proto_cl', fallback=False)
        self.proto_weight = config.getfloat('train', 'proto_weight', fallback=0.1)
        self.proto_neg_num = config.getint('train', 'proto_neg_num', fallback=16)
        self.proto_tau = config.getfloat('train', 'proto_tau', fallback=0.2)
        # 想法 B：语义边剪枝（按码一致性重加权交互边）
        self.use_edge_rw = config.getboolean('train', 'use_edge_rw', fallback=False)
        self.edge_alpha = config.getfloat('train', 'edge_alpha', fallback=5.0)
        self.edge_beta = config.getfloat('train', 'edge_beta', fallback=0.0)
        # 想法 D：跨级码补全（稀疏用户的细码用同群条件众数补全）
        self.use_code_complete = config.getboolean('train', 'use_code_complete', fallback=False)
        # Idea C: code-conditioned propagation weights
        self.use_code_cond = config.getboolean('train', 'use_code_cond', fallback=False)
        # 冷启动：用图（语义邻居）做初始化，并随适应步数衰减
        self.cold_graph_init = config.getboolean('train', 'cold_graph_init', fallback=False)
        self.cold_graph_decay = config.getboolean('train', 'cold_graph_decay', fallback=True)
        # 冷启动起点策略：none=无先验（未训练嵌入）/ global=全体用户均值（标准微调基线）/ graph=码图
        self.cold_init_strategy = config.get('train', 'cold_init', fallback='none')
        # 组合先验：先验 = 全局均值 + λ·码图邻居（cold_init=global_graph 时生效）
        self.cold_graph_lambda = config.getfloat('train', 'cold_graph_lambda', fallback=1.0)
        # 想法 F：码级客户端聚类（服务器只用整数码给客户端分组）
        self.use_client_cluster = config.getboolean('train', 'use_client_cluster', fallback=False)
        self.n_client_clusters = config.getint('train', 'n_client_clusters', fallback=8)
        self.client_cluster = None
        # 想法 J：码桶虚拟交互（跨客户端、带 DP 噪声）
        self.use_virtual_items = config.getboolean('train', 'use_virtual_items', fallback=False)
        # 用户码本训练方式：local=各客户端本地 k-means / stats=联邦 k-means（服务器聚合中心）
        self.user_cb_mode = config.get('train', 'user_cb_mode', fallback='local')
        # 条件注入：按熵门控邻居注入强度
        self.graph_gate_mode = config.get('train', 'graph_gate_mode', fallback='none')
        self.graph_gate_ratio = config.getfloat('train', 'graph_gate_ratio', fallback=0.0)
        # 联邦 k-means 的执行频率 / 混合比例 / 起始轮次（用于寻找精度-检索的折中）
        self.user_cb_interval = config.getint('train', 'user_cb_interval', fallback=1)
        self.user_cb_blend = config.getfloat('train', 'user_cb_blend', fallback=1.0)
        self.user_cb_stats_after = config.getint('train', 'user_cb_stats_after', fallback=0)
        self.virtual_topm = config.getint('train', 'virtual_topm', fallback=5)
        self.virtual_weight = config.getfloat('train', 'virtual_weight', fallback=0.1)
        self.virtual_sigma = config.getfloat('train', 'virtual_sigma', fallback=1.0)
        self.bucket_top = None
        self.cluster_item_cb = None
        if self.cold_graph_init:
            self.cold_init_strategy = 'graph'
        # 基础管线：蒸馏损失形式与学习率调度
        self.distill_loss = config.get('train', 'distill_loss', fallback='mse')
        self.lr_schedule = config.get('train', 'lr_schedule', fallback='const')
        self.max_neighbors = config.getint("train", "max_neighbors", fallback=20)
        self.out_degree = config.getint("train", "out_degree", fallback=10)  # 行为邻居数

        # 鲁棒聚合 / 隐私
        self.trim_ratio = config.getfloat("train", "trim_ratio", fallback=0.1)
        self.trim_mode = config.get("train", "trim_mode", fallback="client")  # client | dim
        self.ldp_epsilon = config.getfloat("train", "ldp_epsilon", fallback=1.0)
        self.ldp_clip = config.getfloat("train", "ldp_clip", fallback=1.0)
        self.kl_threshold = config.getfloat("train", "kl_threshold", fallback=0.5)
        self.codebook_match = config.getboolean("train", "codebook_match", fallback=True)
        self.use_item_codebook_agg = config.getboolean("train", "use_item_codebook_agg", fallback=True)
        # 2026-12-20（芮老师反馈 #1）：对齐后是否把上传的本地码号 remap 到 ref 编号。
        # True = 修复后的行为（默认）；False = 复现旧结果（旧 bug 行为）。
        self.code_align_remap = config.getboolean("train", "code_align_remap", fallback=True)
        # 2026-12-20（芮老师反馈 #2）：算码时是否去掉邻居注入（断开“图→码→图”回流，诊断用）。
        self.code_gen_no_inject = config.getboolean("train", "code_gen_no_inject", fallback=False)

        # 公平性权重
        self.fair_out_strength = config.getfloat("train", "fair_out_strength", fallback=1.0)
        self.fair_rep_weight = config.getfloat("train", "fair_rep_weight", fallback=0.1)
        self.cl_weight = config.getfloat("train", "cl_weight", fallback=0.01)
        self.item_cl_weight = config.getfloat("train", "item_cl_weight", fallback=0.0)

        # 消融开关
        self.use_meta = config.getboolean("train", "use_meta", fallback=True)
        self.use_graph = config.getboolean("train", "use_graph", fallback=True)        # 码共现图
        self.use_behavior = config.getboolean("train", "use_behavior", fallback=True)  # 行为通道
        self.use_privacy = config.getboolean("train", "use_privacy", fallback=True)    # H_u / 加密 / LDP
        self.use_trim = config.getboolean("train", "use_trim", fallback=True)
        self.use_cl = config.getboolean("train", "use_cl", fallback=True)
        self.use_fair = config.getboolean("train", "use_fair", fallback=True)
        self.use_kl = config.getboolean("train", "use_kl", fallback=True)
        self.use_codebook_agg = config.getboolean("train", "use_codebook_agg", fallback=True)
        self.use_entropy_weight = config.getboolean("train", "use_entropy_weight", fallback=True)
        self.use_hard_neg = config.getboolean("train", "use_hard_neg", fallback=False)
        self.hard_neg_ratio = config.getfloat("train", "hard_neg_ratio", fallback=0.5)
        self.hard_neg_topk = config.getint("train", "hard_neg_topk", fallback=10)
        self.cold_lr = config.getfloat("train", "cold_lr", fallback=0.5)


        self.logger.info(
            f"消融开关: Meta={self.use_meta}, Graph={self.use_graph}, Beh={self.use_behavior}, "
            f"Privacy={self.use_privacy}, Trim={self.use_trim}, CL={self.use_cl}, Fair={self.use_fair}, "
            f"KL={self.use_kl}, CodebookAgg={self.use_codebook_agg}, EntropyW={self.use_entropy_weight}")
        self.logger.info(
            f"老师反馈修复: code_align_remap={self.code_align_remap}, "
            f"code_gen_no_inject={self.code_gen_no_inject}, graph_retrieval={self.graph_retrieval}")

        # 共享的用户码本初始化（保证所有客户端同一套码号语义）
        self.seed = config.getint("exp", "random_seed", fallback=42)
        torch.manual_seed(self.seed)
        init_user_cb = [torch.randn(self.user_cluster_num, self.latent_dim) * 0.1
                        for _ in range(self.user_sid_length)]

        self.client_model = []
        self.teacher_optimizer = []
        self.student_optimizer = []
        self.gcn_layers = config.getint("model", "gcn_layers", fallback=2)
        for i in range(self.client_num):
            model = get_model(model_dict, self.dataset_list[i],
                              num_users_global=self.num_users_global,
                              user_offset=self.dataset_list[i].user_offset)
            model.distill_loss = getattr(self, 'distill_loss', 'mse')
            model.init_codebook(self.sids, self.cluster_num,
                                self.user_cluster_num, self.user_sid_length, init_user_cb)
            model = model.to(self.device)
            model.code_gen_no_inject = self.code_gen_no_inject
            if self.gcn_layers > 0:
                # LightGCN++ 主干的本地图；gcn_layers=0 时退化为 MF（消融 w/o GCN）
                model.set_local_graph(self.dataset_list[i].trainset)
            self.client_model.append(model)
            self.teacher_optimizer.append(
                torch.optim.Adam(params=model.parameters(), lr=self.lr, weight_decay=self.weight_decay))

        # 用户码本的本地优化器（VQ 目标）：只更新用户码本
        self.vq_optimizer = []
        for i in range(self.client_num):
            self.vq_optimizer.append(
                torch.optim.Adam(params=self.client_model[i].user_codebook.parameters(),
                                 lr=self.lr, weight_decay=self.weight_decay))
        # student（物品码本蒸馏）沿用独立优化器，和 teacher 分开，保持与原实现一致
        self.student_optimizer = [
            torch.optim.Adam(params=m.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            for m in self.client_model]

        self.server_model = get_model(model_dict, self.dataset_list[0],
                                      num_users_global=self.num_users_global, user_offset=0)
        self.server_model.init_codebook(self.sids, self.cluster_num,
                                        self.user_cluster_num, self.user_sid_length, init_user_cb)
        self.server_model = self.server_model.to(self.device)

        self.server_paramname = [
            'user_codebook.' + str(h) + '.weight' for h in range(self.user_sid_length)] + [
            'item_codebook.' + str(h) + '.weight' for h in range(self.sid_length)]
        if getattr(self, 'use_code_cond', False):
            self.server_paramname = self.server_paramname + ['bucket_mix.weight']
        self.download_paramname = self.server_paramname + ['sid']

        self.early_stopper = EarlyStopper_base(num_trials=self.early_stop_num,
                                               save_path=self.exp_save_name,
                                               client_num=self.client_num)

        # 数据流容器
        self.client_user_codes = []     # 每个客户端：{local_uid: np.ndarray(H_u,)}
        self.semantic_neighbors = []    # 每个客户端：{local_uid: [global_uid, ...]}
        self.behavior_neighbors = []    # 每个客户端：[neighbor_client_id, ...]
        self.client_tokens = []         # 每个客户端的物品 token 集合
        self.meta_grads = [None] * self.client_num
        self.pending_tokens = []        # 增量上传的新物品 token

        # 码级隐私：每个用户自己决定上传几级（H_u）
        random.seed(self.seed)
        self.user_H_u = []
        for d in self.dataset_list:
            hu = []
            for _ in range(d.user_num):
                r = random.random()
                if r < 0.4:
                    hu.append(1)
                elif r < 0.7:
                    hu.append(min(2, self.user_sid_length))
                else:
                    hu.append(self.user_sid_length)
            self.user_H_u.append(hu)

        # 通信统计
        self.comm_log = []
        self.anomaly_log = []
        self.requant_log = []
        # 2026-12-20（芮老师反馈）：对齐置换频率 / 码 churn / 回流诊断日志
        self.align_log = []
        self.code_churn_log = []
        self._code_align_orders = {}
        self._prev_aligned_codes = None

    def build_global_config(self, config):
        self.epoch = config.getint("train", "epoch")
        self.update_frequence = config.getint("train", "update_frequence")
        self.teacher_epoch = config.getint("train", "teacher_epoch")
        self.student_epoch = config.getint("train", "student_epoch")
        self.sid_update_interval = config.getint("train", "sid_update_interval", fallback=10)
        self.recall_k = config.getint("train", "recall_k", fallback=20)
        self.cold_start_eval = config.getboolean("train", "cold_start_eval", fallback=True)

    # ------------------------------------------------------------------ 编码 / 邻居
    def _user_entropy(self, i, local_uid):
        """用该用户交互过的物品码分布算熵（归一化到 [0,1]），作为码熵信号。"""
        items = np.nonzero(self.dataset_list[i].trainset[local_uid])[0]
        if len(items) == 0:
            return 0.0
        codes = self.sids[items].numpy()
        ents = []
        for h in range(self.sid_length):
            counts = np.bincount(codes[:, h], minlength=self.cluster_num).astype(np.float64)
            p = counts / (counts.sum() + 1e-12)
            p = p[p > 0]
            ents.append(float(-(p * np.log(p)).sum() / math.log(self.cluster_num)))
        return float(np.mean(ents))

    def client_init(self):
        sd = self.server_model.state_dict()
        for i in range(self.client_num):
            if self.use_virtual_items and self.bucket_top:
                t2i = {}
                if getattr(self, '_item_tokens', None) is not None:
                    t2i = {tok: it for it, tok in enumerate(self._item_tokens)}
                per = {}
                seen_all = self.dataset_list[i].trainset
                for uid, c in self.client_user_codes[i].items():
                    b = int(c[0]) if len(c) > 0 else -1
                    seen = set(np.nonzero(seen_all[uid])[0].tolist())
                    picked = []
                    for tok in self.bucket_top.get(b, []):
                        it = t2i.get(tok)
                        if it is not None and it not in seen:
                            picked.append(it)
                        if len(picked) >= self.virtual_topm:
                            break
                    if picked:
                        per[int(uid)] = picked
                if per:
                    self.client_model[i].set_virtual_items(per, self.virtual_topm)

            private_state = {k: sd[k] for k in self.download_paramname}
            if self.use_client_cluster and self.cluster_item_cb is not None:
                cbmap = self.cluster_item_cb.get(int(self.client_cluster[i]))
                if cbmap:
                    for k, v in cbmap.items():
                        if k in private_state:
                            private_state[k] = v
            self.client_model[i].load_state_dict(private_state, strict=False)

    def _should_sync_codebook(self):
        """本轮是否上传/聚合**用户码本**。

        只针对用户码本：那是"语义对齐"用的，稳态可以由元梯度维护，不必每轮传。
        物品码本是模型本体（每轮 download 都会用它重建物品 embedding），
        必须每轮聚合，否则物品表示会被冻住，训练直接失效。
        """
        if not self.use_codebook_agg:
            return False
        if self.epoch_i < self.codebook_warmup:
            return True
        if self.codebook_sync_interval <= 0:
            return False
        return self.epoch_i % self.codebook_sync_interval == 0

    def _should_upload_meta(self):
        """本轮是否上传元梯度（周期性上传，降低平均通信量）。"""
        if not self.use_meta:
            return False
        if self.meta_upload_interval <= 0:
            return True
        return self.epoch_i % self.meta_upload_interval == 0



    def match_behavior_neighbors(self):
        """R5：加密物品 ID 盲匹配（服务器只看到 token，看不到物品 ID）。"""
        self.behavior_neighbors = [[] for _ in range(self.client_num)]
        if not self.use_behavior:
            return

        inverted = {}
        for i, tokens in enumerate(self.client_tokens):
            for t in tokens:
                inverted.setdefault(t, set()).add(i)

        for i in range(self.client_num):
            overlap = {}
            for t in self.client_tokens[i]:
                for j in inverted.get(t, ()):
                    if j != i:
                        overlap[j] = overlap.get(j, 0) + 1
            top = sorted(overlap.items(), key=lambda kv: -kv[1])[:self.out_degree]
            self.behavior_neighbors[i] = [j for j, _ in top]

        avg = np.mean([len(b) for b in self.behavior_neighbors])
        self.logger.info(f"Behavior neighbors: avg {avg:.2f} per client (encrypted item id matching)")

    def build_hard_neg_pool(self):
        """用物品码中心构造"码空间近邻表"，作为难负样本的候选池。

        只用全局物品码本，不涉及任何客户端的用户-物品交互，因此不产生额外隐私暴露。
        """
        with torch.no_grad():
            codes = self.sids.long().to(self.device)
            H = codes.shape[1]
            centers = torch.stack([cb.weight.detach() for cb in self.server_model.item_codebook])
            emb = torch.zeros(codes.shape[0], centers.shape[2], device=self.device)
            for h in range(H):
                emb = emb + centers[h][codes[:, h]]
            emb = torch.nn.functional.normalize(emb, dim=1)
            sim = emb @ emb.t()
            sim.fill_diagonal_(-2.0)
            k = min(self.hard_neg_topk, sim.shape[0] - 1)
            _, idx = sim.topk(k, dim=1)
        return idx.cpu().numpy()


    def build_proto_bank(self):
        """用纯码构建多粒度码桶原型（想法 A）。服务器不接触任何用户嵌入。"""
        levels = (1, 2)
        codes_by_gid = {}
        for i in range(self.client_num):
            for uid, codes in self.client_user_codes[i].items():
                codes_by_gid[self.user_offset[i] + uid] = codes

        n_users = max(codes_by_gid) + 1
        dim = self.server_model.user_codebook[0].weight.shape[1]

        pos_c = torch.zeros(n_users, dim, device=self.device)
        pos_f = torch.zeros(n_users, dim, device=self.device)
        buckets = {1: {}, 2: {}}
        with torch.no_grad():
            for gid, codes in codes_by_gid.items():
                L = len(codes)
                vecs = {}
                for lv in levels:
                    h = min(lv, L)
                    c = torch.tensor([int(x) for x in codes[:h]], device=self.device).unsqueeze(0)
                    vec = self.server_model.code_embedding(c).squeeze(0)
                    key = (h, tuple(int(x) for x in codes[:h]))
                    buckets[lv].setdefault(key, []).append(vec)

            proto = {lv: {} for lv in levels}
            for lv in levels:
                for key, vs in buckets[lv].items():
                    proto[lv][key] = torch.stack(vs).mean(0)

            for gid, codes in codes_by_gid.items():
                L = len(codes)
                for lv in levels:
                    h = min(lv, L)
                    key = (h, tuple(int(x) for x in codes[:h]))
                    v = proto[lv][key]
                    if lv == 1:
                        pos_c[gid] = v
                    else:
                        pos_f[gid] = v

            all_fine = list(proto[2].values())
            m = min(self.proto_neg_num, len(all_fine))
            idx = torch.randperm(len(all_fine), device=self.device)[:m]
            neg = torch.stack([all_fine[int(j)] for j in idx])

        self.proto_pos_c, self.proto_pos_f, self.proto_neg = pos_c, pos_f, neg
        self.logger.info(f"[proto] 桶原型: 一级 {len(proto[1])} 个, 二级 {len(proto[2])} 个, 负样本 {m} 个")

    def compute_neighbor_bias(self):
        """R4：服务器用"码重建"生成匿名邻居嵌入并下发（不下发原始 embedding）。

        邻居的表示完全由码 + 全局用户码本重建（sum_h C_h[q_v(h)]），
        所以服务器不需要、也拿不到任何客户端的原始用户向量。
        """
        self.logger.info(f"语义邻居聚合方式: {self.sem_agg_mode}")
        client_embs, gid_emb, gid_codes = [], {}, {}
        # 2026-12-18 fix: use_code_complete 开启时，语义邻居用的是补全后的码；
        # 这里构建邻居 bias / 行为均值也必须用同一份补全码（原先仍用 client_user_codes 的原始码）。
        src_codes = self._codes_for_graph()
        for i in range(self.client_num):
            embs = {}
            for uid, codes in self.client_user_codes[i].items():
                gid = self.user_offset[i] + uid
                codes = src_codes.get(gid, codes)
                c = torch.tensor(codes, dtype=torch.long, device=self.device).unsqueeze(0)
                e = self.server_model.code_embedding(c).squeeze(0).detach()
                embs[uid] = e
                gid_emb[gid] = e
                gid_codes[gid] = np.asarray(codes, dtype=np.int64)
            client_embs.append(embs)

        # 码节点级聚合所需的码本中心（H 级，每级 K x d）
        centers = [cb.weight.detach() for cb in self.server_model.user_codebook]
        H_cb = len(centers)

        def code_node_vec(nbr_lists, own_codes):
            """逐级取邻居的加权众数码，返回这些码节点中心的聚合向量。

            nbr_lists: [(全局邻居 id 列表, 权重)]
            own_codes: 传入则只保留"众数码与自身不同"的级别（code_delta 模式）
            """
            votes = [np.zeros(centers[h].shape[0], dtype=np.float64) for h in range(H_cb)]
            for gids, w in nbr_lists:
                for g in gids:
                    c = gid_codes.get(g)
                    if c is None:
                        continue
                    for h in range(min(H_cb, len(c))):
                        votes[h][c[h]] += w
            parts = []
            for h in range(H_cb):
                if votes[h].sum() <= 0:
                    continue
                k = int(votes[h].argmax())
                if own_codes is not None:
                    own_h = int(own_codes[h]) if h < len(own_codes) else -1
                    if k == own_h:
                        continue
                    if own_h >= 0:
                        parts.append(centers[h][k] - centers[h][own_h])
                    else:
                        parts.append(centers[h][k])
                else:
                    parts.append(centers[h][k])
            if not parts:
                return None
            return torch.stack(parts).mean(0)

        self.neighbor_bias = []
        for i in range(self.client_num):
            bias = {}
            beh_vec = None
            if self.use_behavior and self.behavior_neighbors[i]:
                vecs = []
                for j in self.behavior_neighbors[i]:
                    if client_embs[j]:
                        vecs.append(torch.stack(list(client_embs[j].values())).mean(0))
                if vecs:
                    beh_vec = torch.stack(vecs).mean(0)

            for uid in range(self.dataset_list[i].user_num):
                sem_vec = None
                entry = self.semantic_neighbors[i].get(uid, {}) if self.semantic_neighbors else {}
                f_nbrs = entry.get('first', [])
                s_nbrs = entry.get('second', [])
                if self.sem_agg_mode in ("code", "code_delta"):
                    own = self.client_user_codes[i].get(uid)
                    own = np.asarray(own, dtype=np.int64) if own is not None else None
                    sem_vec = code_node_vec(
                        [(f_nbrs, 1.0), (s_nbrs, 0.5)],
                        own if self.sem_agg_mode == "code_delta" else None)
                else:
                    v1 = [gid_emb[g] for g in f_nbrs if g in gid_emb]
                    v2 = [gid_emb[g] for g in s_nbrs if g in gid_emb]
                    if v1 or v2:
                        parts, weights = [], []
                        if v1:
                            parts.append(torch.stack(v1).mean(0))
                            weights.append(1.0)
                        if v2:
                            parts.append(torch.stack(v2).mean(0))
                            weights.append(0.5)
                        wsum = sum(weights)
                        sem_vec = sum(p * w for p, w in zip(parts, weights)) / wsum
                _codes = self.client_user_codes[i].get(uid)
                bias[self.user_offset[i] + uid] = {
                    'code': int(_codes[0]) if _codes is not None and len(_codes) > 0 else 0,
                    'sem': sem_vec,
                    'beh': beh_vec,
                    'entropy': self._user_entropy(i, uid) if self.use_entropy_weight else 0.5,
                    'degree': int(self.dataset_list[i].trainset[uid].sum()),
                }
            self.neighbor_bias.append(bias)

    def client_download(self):
        """R8：广播全局码本 + SID + 匿名邻居嵌入。"""
        degrees = [int(self.dataset_list[i].trainset[uid].sum())
                   for i in range(self.client_num) for uid in range(self.dataset_list[i].user_num)]
        median_degree = float(np.median(degrees)) if degrees else 1.0

        for i in range(self.client_num):
            private_state = {k: self.server_model.state_dict()[k] for k in self.download_paramname}
            self.client_model[i].load_state_dict(private_state, strict=False)
            # 基线机制：物品 embedding 由（更新后的）物品码本重建
            self.client_model[i].teacher_update()
            self.client_model[i].graph_gate_mode = getattr(self, 'graph_gate_mode', 'none')
            self.client_model[i].graph_gate_ratio = float(getattr(self, 'graph_gate_ratio', 0.0))
            self.client_model[i].set_neighbor_bias(self.neighbor_bias[i], median_degree=median_degree)
            if self.use_edge_rw:
                self.client_model[i].set_edge_reweight(self.edge_alpha, self.edge_beta)
            else:
                self.client_model[i].clear_edge_reweight()
            if self.use_proto_cl and hasattr(self, 'proto_pos_c'):
                self.client_model[i].set_proto_targets(
                    self.proto_pos_c, self.proto_pos_f, self.proto_neg)

    # ------------------------------------------------------------------ 本地训练
    def train_client_model(self):
        # 码引导的难负样本：每轮用当前物品码中心重建一次近邻表（1682×1682，代价可忽略）
        if self.use_hard_neg:
            self.hard_pool = self.build_hard_neg_pool()

        for i in range(self.client_num):
            model = self.client_model[i]
            model.train()

            # 当前用户码（供公平分组 / 语义视图 / 表示层正则使用）
            model.invalidate_layers()
            with torch.no_grad():
                user_codes = model.quantize_users().detach()
            groups = user_codes[:, 0]

            for _ in range(self.update_frequence):
                # 1. teacher：基础推荐损失 + 双层公平 + 双视图对比
                for _ in range(self.teacher_epoch):
                    if self.use_hard_neg and getattr(self, "hard_pool", None) is not None:
                        self.dataset_list[i].UniformSampleHard(
                            self.hard_pool, self.hard_neg_ratio)
                    else:
                        self.dataset_list[i].UniformSample()
                    for batch_users, batch_items, batch_ratings in self.loader_list[i]:
                        model.invalidate_layers()   # 上一批 step 之后 embedding 变了，层缓存作废
                        batch_users = batch_users.to(self.device)
                        batch_items = batch_items.to(self.device)
                        batch_ratings = batch_ratings.to(self.device)

                        if self.use_fair:
                            per_sample = model.per_sample_loss(batch_users, batch_items, batch_ratings)
                            gids_groups = groups[batch_users]
                            weights = output_fair_weights(per_sample, gids_groups,
                                                          strength=self.fair_out_strength)
                            loss = (per_sample * weights).mean()
                        else:
                            loss = model.teacher_loss(batch_users, batch_items, batch_ratings)

                        total_loss = loss

                        if self.use_fair and self.fair_rep_weight > 0:
                            uniq_f = torch.unique(batch_users)
                            rep_loss = model.fairness_representation_soft(
                                uniq_f, groups[uniq_f])
                            total_loss = total_loss + self.fair_rep_weight * rep_loss

                        if self.use_proto_cl:
                            uniq_p = torch.unique(batch_users)
                            total_loss = total_loss + self.proto_weight * model.proto_loss(
                                uniq_p, tau=self.proto_tau)

                        if self.use_cl:
                            uniq = torch.unique(batch_users)
                            view1 = model._user_repr(uniq)
                            with torch.no_grad():
                                uc = user_codes[uniq]
                                view2 = model.code_embedding(uc)
                                if model.sem_bias is not None:
                                    # 语义相关视图：叠加服务器分发的匿名语义邻居嵌入作正样本
                                    view2 = view2 + model.sem_bias[model.global_ids(uniq)]
                            pos_mask = (groups[uniq].unsqueeze(0) == groups[uniq].unsqueeze(1)).float()
                            cl = model.contrastive_loss(view1, view2, pos_mask=pos_mask)
                            total_loss = total_loss + self.cl_weight * cl

                            # 结构增强视图（物品侧）：把物品邻居替换成它的离散码重建
                            if self.item_cl_weight > 0:
                                bi = torch.unique(batch_items)
                                iv1 = model.embedding_item(bi)
                                with torch.no_grad():
                                    iv2 = model.get_item_emb(bi)
                                icl = model.contrastive_loss(iv1, iv2)
                                total_loss = total_loss + self.item_cl_weight * icl

                        if self.use_virtual_items:
                            vl = model.virtual_loss(torch.unique(batch_users), self.virtual_topm)
                            if vl is not None:
                                total_loss = total_loss + self.virtual_weight * vl

                        self.teacher_optimizer[i].zero_grad()
                        total_loss.backward()
                        self.teacher_optimizer[i].step()

                # 2. 用户码本 VQ（联邦 k-means 的本地一步）——只在要同步码本的轮次做
                if self._should_sync_codebook() and getattr(self, 'user_cb_mode', 'local') == 'local':
                    self.vq_optimizer[i].zero_grad()
                    vq_loss, _ = model.user_quant_loss()
                    vq_loss.backward()
                    self.vq_optimizer[i].step()

                # 3. 物品码本蒸馏
                for _ in range(self.student_epoch):
                    if self.use_hard_neg and getattr(self, "hard_pool", None) is not None:
                        self.dataset_list[i].UniformSampleHard(
                            self.hard_pool, self.hard_neg_ratio)
                    else:
                        self.dataset_list[i].UniformSample()
                    for batch_users, batch_items, batch_ratings in self.loader_list[i]:
                        batch_items = batch_items.to(self.device)
                        batch_ratings = batch_ratings.to(self.device)
                        s_loss = model.student_loss(batch_users, batch_items, batch_ratings)
                        self.student_optimizer[i].zero_grad()
                        s_loss.backward()
                        self.student_optimizer[i].step()

            # 4. 元学习内循环（按用户级支持集/查询集）——只在要上传元梯度的轮次做
            if self._should_upload_meta() and (self.epoch_i % self.meta_interval == 0):
                self.meta_grads[i] = self.run_meta(i)
            else:
                self.meta_grads[i] = None

    def run_meta(self, i):
        """R15/R16：对客户端 i 的每个本地用户做支持集适应 -> 查询集元梯度。"""
        model = self.client_model[i]
        ds = self.dataset_list[i]
        level_grads = [torch.zeros_like(c.weight) for c in model.user_codebook]
        n_user = 0

        for uid in range(ds.user_num):
            pos = np.nonzero(ds.trainset[uid])[0]
            if len(pos) < 3:
                continue
            k = min(self.meta_support_size, max(1, len(pos) // 2))
            rng = np.random.default_rng(42 + uid)
            perm = rng.permutation(len(pos))
            support_items = torch.tensor(pos[perm[:k]], dtype=torch.long, device=self.device)
            query_items = torch.tensor(pos[perm[k:]], dtype=torch.long, device=self.device)
            if len(query_items) == 0:
                continue
            s_y = torch.ones(len(support_items), device=self.device)
            q_y = torch.ones(len(query_items), device=self.device)

            out = model.meta_adapt(uid, support_items, s_y, query_items, q_y,
                                   steps=self.meta_steps, lr=self.meta_lr,
                                   temperature=self.meta_temperature)
            grads = model.meta_grads(out)
            for h, g in enumerate(grads):
                if g is not None:
                    level_grads[h] += g
            n_user += 1
            self.requant_log.append(out['requant_err'])

        if n_user > 0:
            level_grads = [g / n_user for g in level_grads]
        return level_grads

    # ------------------------------------------------------------------ 上传
    def client_upload(self):
        """客户端上传：用户码序列（H_u 前缀）+ 本地码本 + 加密物品 token + LDP 元梯度。"""
        self.client_user_codes = []
        self.pending_tokens = []
        upload = {'user_cb': [], 'item_cb': [], 'meta': [], 'n_users': [], 'tokens': [], 'bucket_cnt': [], 'user_stats': []}

        bits_codes = bits_cb = bits_meta = bits_token = 0
        sync_cb = self._should_sync_codebook()
        upload_meta = self._should_upload_meta()

        for i in range(self.client_num):
            model = self.client_model[i]
            model.invalidate_layers()
            codes = model.quantize_users().cpu().numpy()

            per_user = {}
            for uid in range(codes.shape[0]):
                hu = self.user_H_u[i][uid] if self.use_privacy else self.user_sid_length
                per_user[uid] = codes[uid][:hu]
                bits_codes += int(hu) * math.ceil(math.log2(max(self.user_cluster_num, 2)))
            self.client_user_codes.append(per_user)

            if self.use_virtual_items:
                if getattr(self, '_item_tokens', None) is None:
                    self._item_tokens = encrypt_ids(list(range(self.dataset_list[i].trainset.shape[1])))
                bk = {}
                ts_i = self.dataset_list[i].trainset
                for uid in range(codes.shape[0]):
                    b = int(codes[uid][0])
                    d = bk.setdefault(b, {})
                    for it in np.nonzero(ts_i[uid])[0].tolist():
                        tok = self._item_tokens[int(it)]
                        d[tok] = d.get(tok, 0) + 1
                upload['bucket_cnt'].append(bk)

            if getattr(self, 'user_cb_mode', 'local') == 'stats':
                upload['user_cb'].append(None)
                upload['user_stats'].append(self._user_cb_stats(i))
            else:
                upload['user_cb'].append([c.weight.detach().clone() for c in model.user_codebook] if sync_cb else None)
            # 物品码本每轮都传：它是模型本体，download 时要用它重建物品 embedding
            upload['item_cb'].append([c.weight.detach().clone() for c in model.item_codebook])
            upload['n_users'].append(model.num_users_local)
            bits_cb += self.sid_length * self.cluster_num * self.latent_dim * 32
            if sync_cb:
                bits_cb += self.user_sid_length * self.user_cluster_num * self.latent_dim * 32

            # 增量上传：只发本轮的"新物品" token（服务器只看到哈希，看不到物品 ID）
            items = set(np.nonzero(self.dataset_list[i].trainset.any(axis=0))[0].tolist())
            tokens = set(encrypt_ids(sorted(items)))
            if self.client_tokens is None or len(self.client_tokens) <= i:
                self.client_tokens.append(tokens)
                new_tokens = tokens
            else:
                new_tokens = tokens - self.client_tokens[i]
                self.client_tokens[i] |= tokens
            self.pending_tokens.append(new_tokens)
            bits_token += len(new_tokens) * 64

            # 元梯度 + LDP（周期性上传）
            if upload_meta and self.meta_grads[i] is not None:
                grads = [g.detach() for g in self.meta_grads[i]]
                if self.use_privacy:
                    grads = ldp_noise(grads, self.ldp_epsilon, self.ldp_clip)
                upload['meta'].append(grads)
                bits_meta += sum(g.numel() * 32 for g in grads)
            else:
                upload['meta'].append(None)

            self.client_model[i] = model

        self.comm_log.append({
            'codes': bits_codes, 'codebook': bits_cb, 'meta': bits_meta, 'tokens': bits_token,
            'total': bits_codes + bits_cb + bits_meta + bits_token,
        })
        return upload

    # ------------------------------------------------------------------ 聚合
    def detect_anomalies(self):
        """R6：码分布 KL 异常检测（服务器只比较分布，不需要语义标签）。"""
        if not self.use_kl:
            return [True] * self.client_num, [0.0] * self.client_num

        K = self.user_cluster_num
        p_global = np.zeros(K)
        per_client = []
        alpha = 0.1  # 拉普拉斯平滑：每个客户端只有 9 个用户，不平滑会让 KL 被稀疏性主导
        for i in range(self.client_num):
            p = np.zeros(K)
            for codes in self.client_user_codes[i].values():
                if len(codes) > 0:
                    p[int(codes[0])] += 1
            p = (p + alpha) / (p.sum() + alpha * K)
            per_client.append(p)
            p_global += p
        p_global = p_global / (p_global.sum() + 1e-12)

        accepted, kls = [], []
        for i in range(self.client_num):
            p = per_client[i]
            mask = p > 0
            kl = float(np.sum(p[mask] * np.log((p[mask] + 1e-12) / (p_global[mask] + 1e-12))))
            kls.append(kl)
            accepted.append(kl <= self.kl_threshold)

        n_bad = sum(1 for a in accepted if not a)
        self.anomaly_log.append({'kl': kls, 'rejected': n_bad})
        self.logger.info(f"KL anomaly detection: rejected {n_bad}/{self.client_num}, "
                         f"max KL {max(kls):.4f}, mean {np.mean(kls):.4f}")
        return accepted, kls

    @staticmethod
    def _hungarian_match(centers, ref):
        """把客户端码本中心对齐到参考码本的序号空间。

        k-means / VQ 的码号是置换不变的：客户端 A 的第 3 号码可能对应 B 的第 7 号码。
        不做对齐直接平均，聚合出来的全局码本是乱的（R1 的核心陷阱）。
        """
        import torch
        d = torch.cdist(centers, ref)                       # [K, K]
        # 贪心最近邻匹配：对每个参考中心，挑最近的未用客户端中心
        order = []
        used = torch.zeros(d.shape[1], dtype=torch.bool, device=d.device)
        for k in range(d.shape[0]):
            row = d[k].masked_fill(used, float('inf'))
            j = int(row.argmin())
            order.append(j)
            used[j] = True
        return torch.tensor(order, device=d.device)

    def _update_client_clusters(self):
        """用客户端上传的用户码直方图做聚类（服务器不接触任何连续表示）。"""
        if not self.client_user_codes:
            return
        K = max(self.user_cluster_num, 2)
        sig = np.zeros((self.client_num, K), dtype=np.float32)
        for i, per_user in enumerate(self.client_user_codes):
            for uid, c in per_user.items():
                if len(c) > 0:
                    sig[i, int(c[0]) % K] += 1.0
            s = sig[i].sum()
            if s > 0:
                sig[i] /= s
        n_cl = int(min(max(2, self.n_client_clusters), max(2, self.client_num // 3)))
        try:
            from sklearn.cluster import KMeans
            lab = KMeans(n_clusters=n_cl, n_init=5, random_state=0).fit_predict(sig)
        except Exception:
            lab = np.zeros(self.client_num, dtype=int)
        self.client_cluster = [int(x) for x in lab]
        self.logger.info(f"[cluster] 码级客户端聚类完成：{n_cl} 个簇，分布 {np.bincount(lab).tolist()}")

    def _aggregate_cluster_item_cb(self, upload, accepted):
        """按簇聚合物品码本，得到每个簇一份码本。"""
        idx_all = [i for i in range(self.client_num) if accepted[i]] or list(range(self.client_num))
        names = [n for n in self.server_paramname if n.startswith('item_codebook')]
        if not names or self.client_cluster is None:
            return None
        out = {}
        for c in set(self.client_cluster[i] for i in idx_all):
            members = [i for i in idx_all if self.client_cluster[i] == c]
            wsum = sum(upload['n_users'][i] for i in members) or 1
            per_name = {}
            for h, name in enumerate(names):
                acc, wl = None, []
                for i in members:
                    cb = upload['item_cb'][i][h].to(self.device) * (upload['n_users'][i] / wsum)
                    acc = cb if acc is None else acc + cb
                per_name[name] = acc
            out[int(c)] = per_name
        return out

    def _aggregate_bucket_items(self, upload, accepted):
        """想法 J：聚合各客户端的桶级物品计数，加 Laplace 噪声后取 top-M。"""
        idx = [i for i in range(self.client_num) if accepted[i]] or list(range(self.client_num))
        agg = {}
        for i in idx:
            src = upload['bucket_cnt'][i] if i < len(upload['bucket_cnt']) else {}
            for b, d in src.items():
                tgt = agg.setdefault(int(b), {})
                for tok, c in d.items():
                    tgt[tok] = tgt.get(tok, 0) + int(c)
        rng = np.random.default_rng(0)
        out = {}
        for b, d in agg.items():
            noisy = {}
            for tok, c in d.items():
                if c < 2:
                    continue
                noisy[tok] = c + float(rng.laplace(0.0, max(self.virtual_sigma, 1e-6)))
            keep = [tok for tok, v in sorted(noisy.items(), key=lambda kv: -kv[1])
                    if v > 0][: self.virtual_topm * 2]
            if keep:
                out[b] = keep
        return out

    def _user_cb_stats(self, i):
        """联邦 k-means 的客户端一步：对全局中心做分配，返回每级各中心的向量和与计数。"""
        m = self.client_model[i]
        with torch.no_grad():
            R = m._user_repr(torch.arange(m.num_users_local, device=self.device)).detach()
        sums, cnts = [], []
        for cb in m.user_codebook:
            W = cb.weight.detach()
            idx = torch.cdist(R, W).argmin(dim=1)
            S = torch.zeros_like(W)
            C = torch.zeros(W.shape[0], device=W.device, dtype=W.dtype)
            S.index_add_(0, idx, R)
            C.index_add_(0, idx, torch.ones_like(idx, dtype=W.dtype))
            sums.append(S)
            cnts.append(C)
            R = R - W[idx]
        return sums, cnts

    def _update_user_cb_from_stats(self, upload, accepted):
        idx = [i for i in range(self.client_num) if accepted[i]] or list(range(self.client_num))
        if not upload.get('user_stats') or upload['user_stats'][0] is None:
            return
        for h, cb in enumerate(self.server_model.user_codebook):
            W = cb.weight.data
            S = torch.zeros_like(W)
            C = torch.zeros(W.shape[0], device=W.device, dtype=W.dtype)
            for i in idx:
                st = upload['user_stats'][i]
                if st is None:
                    continue
                S += st[0][h]
                C += st[1][h]
            mask = C > 0
            if bool(mask.any()):
                target = S[mask] / C[mask].unsqueeze(1)
                a = float(getattr(self, 'user_cb_blend', 1.0))
                W[mask] = (1.0 - a) * W[mask] + a * target

    # ------------------------------------------------ 2026-12-20 芮老师反馈 #1：码号 remap
    def _align_uploaded_user_codes(self, upload):
        """对齐码本中心后，把 client_upload 产出的本地码号映射到 ref 编号。

        原 bug：aggregate_codebooks() 的 _hungarian_match 只把客户端中心重排后平均，
        但 client_user_codes 仍是本地编号 → 建图 / 邻居重建 / KL / 聚类拿旧码号查新码本。
        现在在 aggregate 之前统一算一次 order（local k -> ref j），先把
        client_user_codes 与 virtual bucket_cnt 的码号重映射，再让 aggregate_codebooks
        复用同一 order。顺带记录“非恒等置换的频率”供老师反馈的实验统计。
        """
        self._code_align_orders = {}
        self._last_align_stats = None
        if not (self.use_codebook_agg and getattr(self, 'codebook_match', True)):
            return
        ucbs = upload.get('user_cb') if isinstance(upload, dict) else None
        if not ucbs or ucbs[0] is None:
            return  # 本轮不同步用户码本（或 stats 模式，没有上传本地码本）
        H = self.user_sid_length
        orders = {}
        per_level = []
        n_nonid = n_total = 0
        for h in range(H):
            ref = self.server_model.user_codebook[h].weight.detach()
            nid = 0
            for i in range(self.client_num):
                local = ucbs[i][h].to(self.device)
                order = self._hungarian_match(local, ref)   # local k -> ref j
                orders[(i, h)] = order
                if not order_is_identity(order.detach().cpu().numpy()):
                    nid += 1
                n_total += 1
            per_level.append({'level': h, 'nonidentity_clients': int(nid),
                              'clients': int(self.client_num)})
            n_nonid += nid
        self._code_align_orders = orders

        users_total = users_changed = 0
        changed_by_level = [0] * H
        entries_by_level = [0] * H
        if self.code_align_remap:
            for i in range(self.client_num):
                per = self.client_user_codes[i]
                ords = [orders[(i, h)].detach().cpu().numpy() for h in range(H)]
                new_per, st = remap_user_codes(per, ords)
                self.client_user_codes[i] = new_per
                users_total += st['users']
                users_changed += st['users_changed']
                for h in range(min(H, len(st['changed_by_level']))):
                    changed_by_level[h] += st['changed_by_level'][h]
                    entries_by_level[h] += st['entries_by_level'][h]
            # 虚拟物品 bucket 计数用的是本地一级码号，也一起换到 ref 编号
            if upload.get('bucket_cnt'):
                for i, d in enumerate(upload['bucket_cnt']):
                    if not d or (i, 0) not in orders:
                        continue
                    o0 = orders[(i, 0)].detach().cpu().numpy()
                    nd = {}
                    for b, tokmap in d.items():
                        nb = int(o0[int(b)])
                        tgt = nd.setdefault(nb, {})
                        for tok, cnt in tokmap.items():
                            tgt[tok] = tgt.get(tok, 0) + cnt
                    upload['bucket_cnt'][i] = nd
            # 同一码号置换也影响 meta 梯度：run_meta 的 grads 按客户端本地码号索引，
            # 这里按 order 散回 ref 编号（g_ref[order[k]] = g_local[k]），否则聚合会加到错中心。
            meta = upload.get('meta')
            if meta:
                for i in range(self.client_num):
                    if not meta[i]:
                        continue
                    new_g = []
                    for h in range(H):
                        g = meta[i][h]
                        if g is None:
                            new_g.append(None)
                            continue
                        o = orders[(i, h)].to(g.device)
                        g2 = torch.zeros_like(g)
                        g2[o] = g
                        new_g.append(g2)
                    meta[i] = new_g

        stats = {'epoch': int(self.epoch_i),
                 'nonidentity_clients': int(n_nonid),
                 'client_levels': int(n_total),
                 'per_level': per_level,
                 'users_total': int(users_total),
                 'users_changed': int(users_changed),
                 'changed_by_level': changed_by_level,
                 'entries_by_level': entries_by_level,
                 'remap_enabled': bool(self.code_align_remap)}
        self._last_align_stats = stats
        self.align_log.append(stats)
        self.logger.info(
            f"[code-align] epoch {self.epoch_i}: non-identity client-levels {n_nonid}/{n_total} "
            f"(per level {[x['nonidentity_clients'] for x in per_level]}), "
            f"users remapped {users_changed}/{users_total}, per-level changed {changed_by_level}")

    def _log_code_churn(self):
        """统计每轮码的 churn（用户码变化比例），用于量化“图信号回流”的大小。"""
        cur = {}
        for i in range(self.client_num):
            off = self.user_offset[i]
            for uid, c in self.client_user_codes[i].items():
                cur[off + uid] = np.asarray(c, dtype=np.int64)
        if self._prev_aligned_codes is not None:
            common = [g for g in cur.keys() if g in self._prev_aligned_codes]
            changed = 0
            by_level = [0] * self.user_sid_length
            for g in common:
                a = self._prev_aligned_codes[g]
                b = cur[g]
                m = min(len(a), len(b))
                if not np.array_equal(a[:m], b[:m]):
                    changed += 1
                    for h in range(m):
                        if int(a[h]) != int(b[h]):
                            by_level[h] += 1
            n = len(common)
            stat = {'epoch': int(self.epoch_i), 'users': n, 'changed': int(changed),
                    'frac': (changed / n if n else 0.0), 'changed_by_level': by_level}
            self.code_churn_log.append(stat)
            self.logger.info(
                f"[code-churn] epoch {self.epoch_i}: {changed}/{n} users "
                f"({stat['frac']:.2%}) changed codes; by level {by_level}")
        self._prev_aligned_codes = cur

    def aggregate_codebooks(self, upload, accepted):
        """R1：簇对齐 + 加权聚合（Trimmed-Mean）+ 广播。

        聚合顺序：先按码号对齐（否则置换不变的簇号会让平均结果错乱），
        再沿"客户端维"做 Trimmed-Mean（去掉最大/最小各 trim_ratio 比例的客户端），
        最后按用户数加权平均（R1 的"加权聚合"）。
        """
        idx = [i for i in range(self.client_num) if accepted[i]]
        if not idx:
            idx = list(range(self.client_num))

        sync_user_cb = upload['user_cb'][0] is not None
        total_users = sum(upload['n_users'][i] for i in idx)

        if sync_user_cb:
            for h in range(self.user_sid_length):
                ref = self.server_model.user_codebook[h].weight.detach()
                aligned, weights = [], []
                for i in idx:
                    local = upload['user_cb'][i][h].to(self.device)
                    if self.codebook_match:
                        # 2026-12-20：优先复用 _align_uploaded_user_codes 预先算好的 order
                        # （同一 ref）；没有时原地重算，兼容直接调用 aggregate_codebooks 的情况
                        order = (getattr(self, '_code_align_orders', None) or {}).get((i, h))
                        if order is None:
                            order = self._hungarian_match(local, ref)
                        tmp = torch.zeros_like(local)
                        tmp[order] = local
                        local = tmp
                    aligned.append(local)
                    weights.append(upload['n_users'][i] / max(total_users, 1))

                stacked = torch.stack(aligned, dim=0)                   # [n, K, d]
                w = torch.tensor(weights, device=self.device)
                w = w / w.sum()
                n = len(idx)
                c = max(1, int(n * self.trim_ratio))
                trimmed_possible = self.use_trim and n - 2 * c >= 1

                if trimmed_possible and self.trim_mode == 'dim':
                    # 文档原文：每个参数维度去掉最大 / 最小的 c 个值，剩余取平均（等权）
                    sorted_t, _ = torch.sort(stacked, dim=0)
                    agg = sorted_t[c:n - c].mean(dim=0)
                elif trimmed_possible:
                    # 客户端级裁剪：按与中位码本的距离剔掉最偏离的两端，剩余按用户数加权平均
                    med = stacked.median(dim=0).values
                    dev = (stacked - med).pow(2).sum(dim=(1, 2))
                    keep = torch.argsort(dev)[c:n - c]
                    ws = w[keep]
                    agg = (stacked[keep] * (ws / ws.sum()).view(-1, 1, 1)).sum(dim=0)
                else:
                    agg = (stacked * w.view(-1, 1, 1)).sum(dim=0)
                self.server_model.user_codebook[h].weight.data.copy_(agg)
        else:
            self.logger.info("本轮不同步用户码本（稳态只传码序列 + 元梯度）")

        # 物品码本：只做一次等权平均（不做簇对齐 / 裁剪）。
        # 物品码本本身由服务器侧的 SID 刷新负责语义，跨客户端只是把它往各客户端蒸馏后的
        # 方向拉一点；如果完全不做平均，它会连续 sid_update_interval 轮冻住，精度会塌。
        if getattr(self, 'use_item_codebook_agg', True):
            for h in range(self.sid_length):
                acc = torch.zeros_like(self.server_model.item_codebook[h].weight)
                for i in idx:
                    acc += upload['item_cb'][i][h].to(self.device)
                self.server_model.item_codebook[h].weight.data.copy_(acc / len(idx))

    def aggregate_meta(self, upload, accepted):
        """R7：元梯度加权聚合 + 外循环更新全局用户码本。"""
        if not self.use_meta:
            return
        idx = [i for i in range(self.client_num) if accepted[i] and upload['meta'][i] is not None]
        if not idx:
            return

        for h in range(self.user_sid_length):
            acc = torch.zeros_like(self.server_model.user_codebook[h].weight)
            cnt = 0
            for i in idx:
                g = upload['meta'][i][h]
                if g is not None:
                    acc += g.to(self.device)
                    cnt += 1
            if cnt:
                acc /= cnt
                self.server_model.user_codebook[h].weight.data.sub_(self.meta_outer_lr * acc)

    def apply_trimmed_mean_guard(self):
        """R3 的数值护栏：聚合后检查 NaN / 数值爆炸并夹紧。

        真正的 Trimmed-Mean 在 aggregate_codebooks 里做（trim_mode=dim 为文档原文的
        逐维去两端；trim_mode=client 为客户端级剔除后加权平均）。
        """
        if not self.use_trim:
            return
        for h in range(self.user_sid_length):
            w = self.server_model.user_codebook[h].weight.data
            if not torch.isfinite(w).all():
                self.logger.warning("检测到非有限码本值，已替换为 0")
                torch.nan_to_num_(w, nan=0.0)
            w.clamp_(-10.0, 10.0)

    def update_item_sid(self):
        """保留 RQFedRec 基线的动态 SID 刷新（不属于码本聚合）。"""
        if self.epoch_i < self.sid_update_interval:
            return False
        if self.epoch_i % self.sid_update_interval != 0:
            return False

        all_items = torch.arange(self.server_model.num_items, device=self.device)
        residual = self.server_model.get_item_emb(all_items).detach().cpu().numpy()
        new_sid = []

        for sid_col in range(self.sids.shape[1]):
            labels, cluster_centers_np = self.fit_codebook(residual)
            cluster_centers = torch.tensor(cluster_centers_np, device=self.device,
                                           dtype=self.server_model.item_codebook[sid_col].weight.dtype)
            labels = torch.cdist(torch.tensor(residual, device=self.device, dtype=cluster_centers.dtype),
                                 cluster_centers).argmin(dim=1)
            self.server_model.item_codebook[sid_col].weight.data.copy_(cluster_centers)
            new_sid.append(labels.cpu().numpy())
            residual = residual - cluster_centers[labels].cpu().numpy()

        self.server_model.sid.copy_(torch.tensor(np.column_stack(new_sid), device=self.device,
                                                 dtype=torch.long))
        # 同步服务器侧的 SID 副本（码熵信号要用最新的物品码）
        self.sids = self.server_model.sid.detach().cpu().clone()
        self.server_model.teacher_update()
        return True

    # ------------------------------------------------------------------ 评测
    def _evaluate(self, split):
        predictions, labels, group_ids, degrees = [], [], [], []
        attrs = self.user_attrs
        for i in range(self.client_num):
            model = self.client_model[i]
            model.eval()
            data_split = getattr(self.dataset_list[i], split)
            label_split = getattr(self.dataset_list[i], split + 'label')
            for user, data in enumerate(data_split):
                data_idx = torch.as_tensor(data, dtype=torch.long, device=self.device)
                this_pred = model.getUsersRating(user, data_idx)
                scores = torch.full((self.dataset_list[i].item_num,), -1.0).to(self.device)
                scores[data_idx] = this_pred.reshape(-1)
                trainset = torch.tensor(self.dataset_list[i].trainset[user] > 0,
                                        device=self.device)
                scores[trainset] = -1.0
                if split == 'test':
                    validset = torch.tensor(self.dataset_list[i].validset[user] > 0,
                                            device=self.device)
                    scores[validset] = -1.0
                prediction = custom_topk(scores, k=max(self.recall_k, 20))[1].cpu().numpy()
                predictions.append(prediction)
                labels.append(label_split[user])
                degrees.append(int(self.dataset_list[i].trainset[user].sum()))
                if attrs is not None:
                    group_ids.append(self.user_offset[i] + user)

        metrics = calculate_all(labels, predictions, [self.recall_k, 10])
        out = {
            'precision@k': metrics[0], 'recall@k': metrics[1], 'f1@k': metrics[2],
            'mrr@k': metrics[3], 'ndcg@k': metrics[4],
        }
        # R25：多样性代理（top-k 去重率）+ 码熵可解释性信号
        out['diversity@k'] = float(np.mean(
            [len(set(p[:self.recall_k].tolist())) / max(self.recall_k, 1) for p in predictions]))
        # 按交互数分桶（稀疏 -> 活跃），用来判断语义邻居到底帮了谁
        if len(degrees) > 8:
            arr = np.asarray(degrees, dtype=float)
            qs = np.quantile(arr, [0.25, 0.5, 0.75])
            names = ['Q1_sparse', 'Q2', 'Q3', 'Q4_dense']
            bucket = np.digitize(arr, qs)
            deg_out = {}
            for b, nm in enumerate(names):
                idxs = np.nonzero(bucket == b)[0].tolist()
                if len(idxs) < 3:
                    continue
                _, rc, _, _, nd = calculate_all([labels[i] for i in idxs],
                                                [predictions[i] for i in idxs],
                                                [self.recall_k, 10])
                deg_out[nm] = {'n': len(idxs), 'recall10': float(rc[1]), 'ndcg10': float(nd[1])}
            out['degree_buckets'] = deg_out
        if attrs is not None:
            out['group'] = group_fairness(labels, predictions, group_ids, attrs, self.recall_k)
        return out

    def evaluate_valid(self):
        return self._evaluate('valid')

    def evaluate_test(self):
        return self._evaluate('test')

    def evaluate_coldstart(self, steps_list=(1, 3, 5)):
        """R21：新用户冷启动 —— 留出用户只用少量支持交互做 k 步适应，再看排序效果。

        留出用户完全不参与训练（见 make_cold_users），support 是他们的历史交互，
        评测目标是其 test 标签；排序前屏蔽 support 物品。
        """
        k = self.recall_k
        results = {}
        for steps in steps_list:
            labels, preds = [], []
            for i in range(self.client_num):
                ds = self.dataset_list[i]
                model = self.client_model[i]
                cold = getattr(ds, "cold_users", None)
                if not cold:
                    continue
                for uid in sorted(cold):
                    support = ds.cold_support.get(uid)
                    if support is None or len(support) < 2:
                        continue
                    gid = int(model.user_offset + uid)
                    base_vec = None
                    if self.cold_init_strategy == 'global':
                        with torch.no_grad():
                            ar = torch.arange(model.num_users_local, device=self.device)
                            all_repr = model._user_repr(ar)
                            base_vec = all_repr.mean(dim=0, keepdim=True)
                    elif self.cold_init_strategy in ('graph', 'global_graph') and getattr(model, 'sem_bias', None) is not None:
                        # 先取"不含图"的基础表示
                        saved_mode = model.sem_inject_mode
                        model.sem_inject_mode = 'none'
                        with torch.no_grad():
                            base_vec = model._user_repr(
                                torch.tensor([int(uid)], device=self.device)).detach()
                        model.sem_inject_mode = saved_mode
                        # 再按当前步数衰减地注入图先验
                        eg = model.sem_bias[gid].unsqueeze(0)
                        lam = float(model.lam_sem[gid])
                        rho = (steps / float(max(steps_list))) if self.cold_graph_decay else 0.0
                        base_vec = base_vec + (1.0 - rho) * lam * eg
                        if self.cold_init_strategy == 'global_graph':
                            with torch.no_grad():
                                ar2 = torch.arange(model.num_users_local, device=self.device)
                                gmean = model._user_repr(ar2).mean(dim=0, keepdim=True)
                            base_vec = base_vec + self.cold_graph_lambda * gmean
                    emb = model.adapt_user(
                        uid, torch.tensor(support, dtype=torch.long, device=self.device),
                        steps=steps, lr=self.cold_lr, temperature=self.meta_temperature,
                        base_vec=base_vec)
                    # adapt_user 返回形状为 [1, d]（因为 _user_repr 带 batch 维），
                    # 必须先压平，否则下面用物品下标去索引第 0 维会越界（CUDA 断言崩溃）
                    emb = emb.reshape(-1)
                    scores = model.f(torch.matmul(emb, model.embedding_item.weight.t()))
                    scores[torch.tensor(support, dtype=torch.long, device=self.device)] = -1.0
                    preds.append(custom_topk(scores, k=k)[1].cpu().numpy())
                    labels.append(ds.testlabel[uid])
            if labels:
                _, recalls, _, _, ndcgs = calculate_all(labels, preds, [k])
                results[steps] = {'recall': float(recalls[0]), 'ndcg': float(ndcgs[0]), 'n': len(labels)}
            else:
                results[steps] = {'recall': 0.0, 'ndcg': 0.0, 'n': 0}
        return results

    # ------------------------------------------------------------------ 主循环
    def _apply_lr_schedule(self, epoch_i):
        """余弦退火：把各客户端优化器的 lr 按 cos 曲线衰减。"""
        base_lr = self.lr
        frac = min(1.0, epoch_i / max(1, self.epoch - 1))
        cur = 0.5 * base_lr * (1.0 + math.cos(math.pi * frac))
        for opt in self.teacher_optimizer:
            for g in opt.param_groups:
                g['lr'] = cur

    def fit(self):
        if getattr(self, 'lr_schedule', 'const') == 'cosine':
            self._apply_lr_schedule(0)

        for epoch_i in range(self.epoch):
            if getattr(self, 'lr_schedule', 'const') == 'cosine':
                self._apply_lr_schedule(epoch_i)
            start_time = time.time()
            self.epoch_i = epoch_i

            if epoch_i == 0:
                self.client_init()
                self.logger.info(f"Finish init client model in {(time.time() - start_time):.2f}s")

            self.train_client_model()
            self.logger.info(f"Finish client train in {(time.time() - start_time):.2f}s")

            upload = self.client_upload()
            self.logger.info(f"Finish upload in {(time.time() - start_time):.2f}s")

            # 2026-12-20（芮老师反馈 #1/#2）：先算对齐 order 并把码号 remap 到 ref 编号；
            # 再统计码 churn（衡量回流大小）。这两步都在 KL 检测 / 建图之前。
            self._align_uploaded_user_codes(upload)
            self._log_code_churn()

            accepted, kls = self.detect_anomalies()

            # 物品码本每轮都要聚合（模型本体）；用户码本只在 sync 轮聚合
            if self.use_client_cluster:
                self._update_client_clusters()
            if self.use_item_codebook_agg or self.use_codebook_agg:
                self.aggregate_codebooks(upload, accepted)
            if self.use_client_cluster:
                self.cluster_item_cb = self._aggregate_cluster_item_cb(upload, accepted)
            if getattr(self, 'user_cb_mode', 'local') == 'stats':
                _iv = max(1, int(getattr(self, 'user_cb_interval', 1)))
                _after = int(getattr(self, 'user_cb_stats_after', 0))
                if epoch_i >= _after and (epoch_i % _iv == 0):
                    self._update_user_cb_from_stats(upload, accepted)
            if self.use_virtual_items:
                self.bucket_top = self._aggregate_bucket_items(upload, accepted)
            self.aggregate_meta(upload, accepted)
            self.apply_trimmed_mean_guard()

            if epoch_i > 0:
                self.update_item_sid()

            if self.use_graph:
                self.build_code_cooccurrence_graph()
            else:
                self.semantic_neighbors = [{} for _ in range(self.client_num)]

            self.match_behavior_neighbors()
            self.compute_neighbor_bias()
            if self.use_proto_cl:
                self.build_proto_bank()

            self.client_download()
            self.logger.info(f"Finish download in {(time.time() - start_time):.2f}s")

            valid_metric = self.evaluate_valid()
            self.logger.info(
                f"[epoch {epoch_i}] valid recall@{self.recall_k}: {valid_metric['recall@k'][0]:.4f}, "
                f"ndcg@{self.recall_k}: {valid_metric['ndcg@k'][0]:.4f}, "
                f"comm: {self.comm_log[-1]['total'] / 1e6:.3f} Mbit")

            if epoch_i < self.sid_update_interval:
                self.logger.info(f"Skip early stop before warm epoch {self.sid_update_interval}.")
                continue

            # 模型选择口径与原实现对齐：按 valid Recall@10 选最优（索引 1 = @10，索引 0 = @20）
            if not self.early_stopper.is_continuable(
                    self.client_model, valid_metric['recall@k'][1], all_accuracy=valid_metric):
                self.logger.info(f'early stop at epoch {epoch_i}')
                self.logger.info(f"validation: best recall@10: {self.early_stopper.best_accuracy}")
                self.client_model = self.early_stopper.model_load(self.client_model)
                break

        test_metric = self.evaluate_test()
        self.logger.info(f"[test] " + ", ".join(
            f"{k}: {v}" for k, v in test_metric.items() if k not in ('group', 'degree_buckets')))
        if 'group' in test_metric:
            self.logger.info(f"[test group fairness] {test_metric['group']}")
        if 'degree_buckets' in test_metric:
            self.logger.info(f"[test degree buckets] {test_metric['degree_buckets']}")

        # R21 冷启动
        if getattr(self, 'cold_start_eval', True):
            cs = self.evaluate_coldstart()
            self.logger.info(f"[cold start] {cs}")

        if self.requant_log:
            self.logger.info(f"再量化损失 (relax -> argmax) 平均: {np.mean(self.requant_log):.6f}")
        if self.comm_log:
            self.logger.info(f"平均每轮通信量: {np.mean([c['total'] for c in self.comm_log]) / 1e6:.3f} Mbit")
        if self.anomaly_log:
            self.logger.info(f"异常检测: 平均每轮剔除 {np.mean([a['rejected'] for a in self.anomaly_log]):.2f} 个客户端")
        if self.align_log:
            tot_cl = sum(x['client_levels'] for x in self.align_log)
            nid = sum(x['nonidentity_clients'] for x in self.align_log)
            ut = sum(x['users_total'] for x in self.align_log)
            uc = sum(x['users_changed'] for x in self.align_log)
            self.logger.info(
                f"[code-align summary] rounds={len(self.align_log)} "
                f"non-identity client-levels {nid}/{tot_cl}, users remapped {uc}/{ut}")
        if self.code_churn_log:
            self.logger.info(
                f"[code-churn summary] rounds={len(self.code_churn_log)} mean changed-user fraction "
                f"{float(np.mean([x['frac'] for x in self.code_churn_log])):.4f}")
