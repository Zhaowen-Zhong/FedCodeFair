# FedCodeFair

跨用户联邦图推荐的离散码元学习框架（FedCodeFair-B）的**私有**工作仓库。

本仓库与任何公开仓库无关联，仅用于本课题的代码开发与实验记录。

## 分支结构

| 分支 | 内容 | 用途 |
|---|---|---|
| `main` | RQFedRec 原始基线（对应上游 `main @164d4e5`，未做任何改动） | 只读对照，**不要往这里提交** |
| `fedcodefair` | 按 `B版.docx` / `结构细节.docx` 逐条还原后的实现 | 日常开发与实验 |

对比两个分支：

```bash
git diff main fedcodefair --stat
git diff main fedcodefair -- model/RQFedRec.py
```

## 改造内容（相对 main）

新增 5 个文件、修改 6 个文件，共 +1696 / -120 行。

| 文件 | 说明 |
|---|---|
| `model/RQFedRec.py` | LightGCN++ 用户侧 2 跳传播；用户码本 + RQ-VQ；Gumbel 松弛元学习；码熵驱动的 α/β/γ 层权重；双视图对比学习；双层公平 |
| `flalgorithm/rqfedrec.py` | 码共现图（前缀匹配 + 2 级跳转）；码本簇对齐加权聚合；加密物品 ID 盲匹配；KL 异常检测；Trimmed-Mean；元梯度聚合；H_u；通信统计；@20 评价 |
| `utils/privacy.py` | 新增：加密物品 ID、LDP 加噪 |
| `utils/fairness.py` | 新增：JS 散度、组间码分布正则、输出层群体梯度缩放 |
| `utils/metric.py` | 新增群体公平差距计算 |
| `utils/utils.py` | 全局用户 ID 偏移分配 |
| `dataset/dataset.py` | `user_offset` 字段 |
| `config/ml100k/rqfedrec_fedcodefair.ini` | 新增：全量配置与消融开关 |
| `datasets/ml100k_100/user_attrs.json` | 新增：943 用户的敏感属性（**仅用于评测**） |
| `FedCodeFair_实现说明.md` | 逐条映射文档要求到实现位置，含 4 处有意偏差 |

## 运行

```bash
python -m entry.rqfedrec --config=config/ml100k/rqfedrec_fedcodefair.ini
```

消融开关（配置里逐项可关）：

```
use_meta / use_graph / use_behavior / use_privacy / use_trim /
use_cl / use_fair / use_kl / use_codebook_agg / use_entropy_weight /
use_item_codebook_agg
```

外加 `gcn_layers = 0`（退化为 MF，用于 "w/o GCN" 消融）。

## 数据

`datasets/ml100k_100/` 为仓库自带数据（100 客户端、943 用户、1682 物品 + 1536 维物品预训练向量）。
`user_attrs.json` 从 ml-100k 原始 `u.user` 生成，索引为全局用户 ID（0-based）。

## 实验记录约定（待补充）

- 每次实验按 `log/<exp_name>/<output>/` 保存 config 快照与日志；
- 结果表统一落在 `results/`（后续建立）。
