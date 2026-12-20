# 评测 / 跑实验脚本（与 `实验数据整理1.xlsx` 各表对应）

这些是服务器上**实际跑出表里数字的脚本原样副本**（未改逻辑）；放这里是为了让每条实验数据都能在仓库里找到出处。
脚本里的路径是当时的运行环境（`/root/autodl-tmp/FedCodeFair`、`/root/miniconda3/bin/python`、`datasets/`、`log/FedCodeFair/<run>/`），换机器需按环境改。

## `eval/` → 表对应

| `实验数据整理1.xlsx` 的页/表 | 脚本 | 说明 |
|---|---|---|
| **可达性与检索** · 表1 跨客户端可达性（t=1/2） | `reach_eval.py` | 真邻居=Jaccard top-10；本地二跳、码图命中、随机、并集、零命中、覆盖提升；用法 `python reach_eval.py <config.ini> <run_name> [th]`（默认 th=2） |
| **可达性与检索** · 表2 检索质量 P@10（main/km_after × 前缀/中心/上界/随机） | `eval_graph_quality2.py` | 前缀用 `prefix_neighbors(codes, 2)`；`eval_graph_quality.py` 是旧版（保留） |
| **可达性与检索** · 表3 统一候选数 k=10（reach_fair） | `reach_fair.py` | 只比“候选≥10 的用户”，各方法 top-10 |
| **覆盖与隐私-效用** · 表1 覆盖-精度（t=1/2/3） | `coverage_curve2.py` | `coverage_curve.py` 是旧版 |
| **覆盖与隐私-效用** · 表2 隐私-效用（L×6 bit → P@10/覆盖） | `privacy_curve.py`、`privacy_utility.py` | 上传前 L 级码；随机基线 0.0014/0.0020 见脚本 |
| **隐私攻击** · 交互重建 R@10 / 性别推断（5 折） | `privacy_attack.py` | 完整嵌入 / 仅码重建 / 随机 / 多数类；ML-100K 属性测试力不足的判定也在此 |
| **冷启动** · 表2 冷启动重评（只换 cold_lr） | `cold_recheck.py` | 不重训，只换 `cold_lr` 重评（R@10、K=10）；`cold_table.py` / `cold_summary.py` / `cold_compare.py` 汇总 |
| **精度** · 显著性/配对检验 | `paired_test.py` | 配对比较（噪声/显著性） |
| **精度** · 消融统计 | `ab_stats.py` | 消融表汇总 |
| **通信** | — | 没有单独脚本：`comm_log` 在 `flalgorithm/rqfedrec.py` 的 `client_upload`/`fit` 里记录（`codes/codebook/meta/tokens/total`）；表里的 1258.29 / 629.15 等是 `sid_length × cluster_num × latent_dim × 32 bit` 的理论/日志值 |

## `run/` → 起训练

- `run_one.sh <name> [key=value ...]`：ML-100K（复制 `config/ml100k/rqfedrec_fedcodefair.ini` 成 `run_<name>.ini`、套 override、跑 `entry.rqfedrec`）。
- `run_ml1m.sh <name> path=./datasets/ml1m82 cluster_num=1024 cl_weight=0.001 meta_lr=0.001 [key=value ...]`：ML-1M。
- 例：`bash scripts/run/run_one.sh ml100k_loo_full cl_weight=0.001 meta_lr=0.001`；`bash scripts/run/run_ml1m.sh ml82_wo_kl path=./datasets/ml1m82 cluster_num=1024 cl_weight=0.001 meta_lr=0.001 use_kl=False`。

## 注意

- 这些数字是**旧代码线**（`fedcodefair`）的结果：ML-100K main/MF 是 12-01 旧代码（`meta_lr=0.01`）；nograph/prefix/center 是 12-02 代码（`meta_lr=0.001`）；LOO/2×2 与 ML-1M clean 是 12-18 代码（`meta_lr=0.001`）——读 `实验数据整理1.xlsx` 精度表第 3 行与第 35–38 行“读表结论”；
- 表里“—”是当时未计算/未记录（如基线 R@20、ML-100K 基线早停），不是脚本漏跑；
- `datasets/` 与 `log/FedCodeFair/<run>/` 的 checkpoint 没有进仓库（数据大）；脚本默认它们按服务器路径存在。

## 2026-12-20 · 回应芮老师两个疑点的开关（fedcodefair 分支）

**#1 码号对齐 remap（bugfix，默认开启）**
- `code_align_remap = True`（默认）：`_align_uploaded_user_codes()` 在 `aggregate_codebooks()` 之前用同一份 `_hungarian_match(local, ref)` 得到 `order`（local k → ref j），把 `client_user_codes` 按 `order[old_code]` 重映射到 ref 编号；`aggregate_codebooks` 复用同一 order，`bucket_cnt` 的一级码号、以及 meta 梯度（按本地码号索引）也一起按 order 换到 ref 编号。**之后**才做 KL 检测、客户端聚类、建图、`compute_neighbor_bias`、`build_proto_bank`。
- `code_align_remap = False`：复现旧结果（旧行为）。
- 日志：`[code-align] epoch ... non-identity client-levels a/b (per level [...]), users remapped c/d`；收尾有 `[code-align summary]`。
- 单测：`python tests/test_code_align.py`（不依赖 torch；两码互换 / 局部级置换 / 恒等）。

**#2 图信号回流诊断**
- `code_gen_no_inject = True`：`quantize_users()` 与 `user_quant_loss()` 用 `_code_user_repr()`（临时屏蔽 sem/beh bias，只用 base 表示）→ “算码不带注入”的一臂，断开 图→码→图 回流。
- 每轮日志：`[code-churn] epoch ... k/n users (x%) changed codes; by level [...]`（对齐后相邻两轮用户码变化比例，量化回流大小）。
- 三臂对照（同模型、同 `nbr_scale`、同 `sem_inject_mode=bias`、`sem_inject_pos=out`，只换邻居来源）：
  1. 无图：`use_graph=False`
  2. 码图：默认 `graph_retrieval=prefix`
  3. 训练集 Jaccard kNN 图：`graph_retrieval=jaccard`（**仅离线诊断，不写进论文方法**；同一 `max_neighbors`、1/2-hop 权重 1.0/0.5、同 `gid_emb` 重建与 λ 公式；Jaccard>0 的 top-k 为 first，接下来的 top-k 为 second）
  4. 回流臂：`graph_retrieval=prefix` + `code_gen_no_inject=True`（对照主码图）
- 判定：Jaccard 涨而码图不涨 → 优先修码号/召回；两者都不涨 → 优先查注入方式。
- 注意：`code_align_remap=True` 是修复后的行为，**与 294bf0e 及之前的旧结果不再逐位一致**；要复现旧结果设 `code_align_remap=False`。
