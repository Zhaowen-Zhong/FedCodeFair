# FedCodeFair-B 代码改造说明（study-note 分支）

本文档把 `B版.docx` 与 `结构细节.docx` 里写到的机制逐条映射到实现位置。
判定口径：文档写到的每个机制都有真实实现 + 独立开关 + 对应指标。

**主干已切到 LightGCN++（`gcn_layers = 2`），MF 保留为消融开关（`gcn_layers = 0`）。**
`main` 分支未做任何改动，作为原始基线对照。

## 0. 文件清单

| 文件 | 改动 |
|---|---|
| `model/RQFedRec.py` | 重写：LightGCN++ 用户侧 2 跳传播、用户码本 + RQ-VQ、Gumbel 松弛元学习、层权重 α/β/γ + 虚拟节点 λ、双视图 CL、双层公平 |
| `flalgorithm/rqfedrec.py` | 重写：码本簇对齐加权聚合、码共现图（前缀 + 2 级跳转）、加密物品匹配、KL 异常、Trimmed-Mean、元梯度聚合、H_u、通信统计、@20 / 公平 / 冷启动 / 多样性评测 |
| `dataset/dataset.py` | 新增 `user_offset`（全局用户 ID 映射） |
| `utils/utils.py` | `get_split_dataset` 分配全局用户偏移；`get_model` 透传参数 |
| `utils/metric.py` | 新增 `group_fairness` |
| `utils/privacy.py` | 新增：加密物品 ID、LDP 加噪、比特统计 |
| `utils/fairness.py` | 新增：JS 散度、组间码分布正则、输出层群体梯度缩放 |
| `config/ml100k/rqfedrec_fedcodefair.ini` | 新增：FedCodeFair-B 全量配置与消融开关 |
| `datasets/ml100k_100/user_attrs.json` | 新增：943 用户的性别 / 年龄段 / 职业（**只用于评测**） |

---

## 1. 主干：LightGCN++（R9 / R14）

**为什么不做 MF**：码共现图的终点是"语义邻居注入本地图"，MF 没有本地图可注；
且 α/β/γ 是 LightGCN++ 的层组合权重，MF 下只能改名，机制会丢。

**怎么落地**（`model.set_local_graph` / `_propagate` / `_user_repr`）：

- 物品节点是全局的（物品表示由物品码本重建），所以传播只在用户侧做，不会产生跨客户端分叉；
- 对称归一化邻接 `A[u,i] = 1/sqrt(d_u·d_i)`，只保留观测边；
- 三层：`e⁰` = 用户嵌入，`e¹ = A·E_item`（一跳），`e² = A·(Aᵀ·E_user)`（两跳）；
- **α/β/γ = 这三层的逐用户权重**，由码熵驱动（文档 4.4："高熵 → 增大 β 强调低度数邻居"）：
  `score = [1.0, 熵, 0.5·熵] → softmax`。兴趣集中（低熵）时 α 占优、更信任自身；
  兴趣分散（高熵）时 β 上升、更多依赖邻居聚合，γ 作两跳的弱补充。
- 语义 / 行为邻居作为**虚拟节点**注入：层组合之后再按 λ 加权，不混进 α/β/γ：
  `λ_beh = min(deg/median_deg, 1)`，`λ_sem = 1 - λ_beh`（稀疏用户更依赖语义邻居）。

`gcn_layers = 0` 时退化为 MF，用于消融 "w/o GCN"。

---

## 2. 码共现图（最高优先级，R2 / R4）

### 结构
用户-码二部图：左侧用户，右侧 `(h, k)` 码节点（第 h 级的第 k 个码），用户连它在各级选中的码。

### 邻居判定：共享前缀
RQ-VQ 是残差的，第 h 级码脱离前 h-1 级没有语义。所以：

```
语义相同长度(u,v) = 最长公共前缀长度，且 ≤ min(H_u, H_v)
邻居 <=> 该长度 ≥ 阈值，阈值取 min(sem_threshold, H_u)
```

这样既避免"任意共享某个码"连出噪声边，又保证高隐私用户（H_u 小）不被完全孤立。

### 2 级跳转
一级邻居 `v` 的邻居（去掉自己与一级邻居）构成二级语义邻居，
对应文档"多级跳转 / 从码邻居对应的其他用户聚合"。
服务器下发时按 `1.0 : 0.5` 加权合并两跳的匿名表示。

### 可观测性
每轮日志输出：平均 1 跳邻居数、平均 2 跳邻居数、孤立用户比例、桶数量、最大桶大小
（`graph_stats`），这是后面"码分布差异""公平性"论证的证据。

### 隐私
服务器只用**码重建**邻居表示 `Σ_h C_h[q_v(h)]`，不下发任何原始 embedding。

---

## 3. 服务器侧其余机制

| 条目 | 实现 | 说明 |
|---|---|---|
| R1 全局码本加权聚合 | `aggregate_codebooks()` | 先**簇对齐**（k-means 簇号置换不变，不对齐平均即错）再加权 |
| R3 Trimmed-Mean | 同上 + `apply_trimmed_mean_guard()` | `trim_mode=dim` 为文档原文逐维去两端；`client` 为客户端级剔除后加权 |
| R5 行为邻居 | `match_behavior_neighbors()` + `encrypt_ids()` | blake2b token 盲匹配，只传新增物品 |
| R6 KL 异常检测 | `detect_anomalies()` | 码分布 KL + 拉普拉斯平滑，超阈值不进聚合 |
| R7 元梯度聚合 | `run_meta()` → `aggregate_meta()` | 客户端算对用户码本的元梯度，LDP 后上传，服务器外循环更新；**周期性上传**（`meta_upload_interval`） |
| R8 广播 | `client_download()` | 物品码本 + 用户码本 + SID + 匿名邻居表示 |

### 通信节奏（对应结构细节（一)(3)"上传的是码序列，而非码本"）

| 内容 | 频率 | 开关 |
|---|---|---|
| 用户码序列 + 加密 token | 每轮 | 始终 |
| 码本（物品 + 用户） | 预热 5 轮 + 每 20 轮对齐一次 | `codebook_warmup` / `codebook_sync_interval` |
| 元梯度 | 每 5 轮 | `meta_upload_interval` |

`comm_log` 只统计当轮真实上传的比特，所以报出来的是**平均每轮**通信量，不会被"码本每轮都传"虚增。

---

## 4. 客户端侧其余机制

| 条目 | 实现 | 说明 |
|---|---|---|
| R10 RQ-VQ | `init_codebook` / `quantize_users` / `user_quant_loss` | 物品码本沿用 RQFedRec；**新增用户码本**，量化对象是与推荐同一个表示 |
| R11 上传码序列 | `client_upload()` | 按每个用户自己的 H_u 截断前缀 |
| R12 码级隐私 | `user_H_u` | 按用户而非按客户端：40% 传 1 级 / 30% 传 2 级 / 30% 全级 |
| R13 双通道注入 | `set_neighbor_bias()` | 修掉了原代码 user_id 错位（原来只有 client 0 生效） |
| R15 元学习 | `meta_adapt()` | θ=用户码本，φ=码分配偏移；Gumbel 松弛 + argmax 再量化 + 再量化损失上报 |
| R16 支持/查询集 | `run_meta()` | 按**用户**切分，不再把 batch 前后对半切 |
| R17 双视图 CL | `contrastive_loss()` | 结构增强视图 + 语义相关视图（同码簇跨用户正样本）；物品侧视图默认关 |
| R18 输出层公平 | `output_fair_weights()` | 码空间分组（不用敏感属性），表现差的组梯度放大 |
| R19 表示层公平 | `fairness_representation_soft()` | 软分配下最小化组间 JS、最大化组内熵 |
| R20 LDP | `ldp_noise()` | 裁剪 + 高斯噪声，ε 可配 |

---

## 5. 评测

| 条目 | 实现 |
|---|---|
| R22 Recall/NDCG@20 | `recall_k=20`，同时报 @10 |
| R23 群体公平 | `group_fairness()`：gender / age_group / occupation 的组间差距与标准差 |
| R24 通信效率 | `comm_log`：码序列 + 码本 + 元梯度 + 加密 token 的比特数 |
| R25 可解释性/多样性/异常 | 码熵、`diversity@k`（top-k 去重率）、`anomaly_log` |
| R21 冷启动 | `evaluate_coldstart()`：1/3/5 步适应（默认关，`cold_start_eval` 打开） |

---

## 6. 与文档的有意偏差（4 处）

1. **物品码本不做簇对齐聚合**：只做一次等权平均。物品码本的语义由服务器侧 SID 刷新负责，
   对齐/裁剪在 512×128 的尺寸上开销大而收益小；完全不做平均会让物品表示连续 19 轮冻住，精度会塌。
2. **上传的码不含 φ**：φ（元学习个性化偏移）只用于推理适应与冷启动。
   如果 φ 影响上传码，图的成员关系每轮都会抖，码共现图的所有结论都会被污染。
3. **用户 embedding 不出本地**：因此"全局模型"= 码本 + SID + 邻居；
   物品 embedding 由物品码本重建（基线机制），用户侧按个性化联邦处理。
4. **码共现图加了两条约束**：必须共享前缀、不同 H_u 用户只在 `min(H_u,H_v)` 上比较。

---

## 7. 怎么跑

```bash
python -m entry.rqfedrec --config=config/ml100k/rqfedrec_fedcodefair.ini
```

消融开关：`use_meta / use_graph / use_behavior / use_privacy / use_trim / use_cl / use_fair / use_kl / use_codebook_agg / use_entropy_weight / use_item_codebook_agg`，
外加 `gcn_layers=0`（w/o GCN，退化 MF）。

## 8. 逐条核对结果（35 项）

用 `_analysis/verify_requirements.py` 对代码做特征级核对，结果 **35/35 命中**：

- 服务器侧 12 项：码本聚合、簇对齐、Trimmed-Mean、码共现图、前缀匹配、2 级跳转、码重建匿名邻居、
  加密物品匹配、KL 异常、元梯度聚合、广播、H_u 自适应阈值
- 客户端侧 15 项：LightGCN++ 传播、对称归一化、码熵层权重、RQ-VQ、H_u、双通道注入、稀疏度 λ、
  元学习内循环、松弛+再量化、支持/查询集、双视图 CL、输出层公平、表示层公平、LDP、码本按需上传
- 评测 8 项：@20 指标、群体公平、通信统计、冷启动、多样性、再量化损失、异常率、敏感属性隔离

## 9. 还没做的（实验/分析层，不影响跑通与主表）

1. **码熵驱动的"多样性调节"机制**：现在只有多样性指标，没有按熵调节推荐输出的机制。
2. **个性化指标"群体码空间自由度比值"**：文档定义较模糊，需要先确定比值口径。
3. **"码分布熵与推荐多样性的相关性"**：两个量都已在日志里，相关系数可离线算，未内联。
4. **投毒攻击脚本**：KL 检测已实现，但没有注入恶意客户端的攻击实验脚本。

另有数据集侧：Gowalla / Amazon-Book / ML-1M 的切分与 1536 维物品向量尚未准备；
基线复现与 H / K / K_u / ε / τ 的网格实验也未开始。
