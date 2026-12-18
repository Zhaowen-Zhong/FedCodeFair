"""汇总 A/B 结果：总体方差 + 分桶（Q1-Q4）对比。"""

import io
import os
import re
import statistics as st

BASE = "/root/autodl-tmp/FedCodeFair"
runs_on = ["gab_on42", "gab_on43", "gab_on44"]
runs_off = ["gab_off42", "gab_off43", "gab_off44"]
pat_t = re.compile(r"recall@k: \[([^\]]+)\].*?mrr@k: \[([^\]]+)\].*?ndcg@k: \[([^\]]+)\]")
pat_d = re.compile(r"\[test degree buckets\] (\{.*\})")


def parse(name):
    p = os.path.join(BASE, f"train_{name}.log")
    if not os.path.isfile(p):
        return None
    t = io.open(p, encoding="utf-8", errors="ignore").read()
    line = [l for l in t.splitlines() if "[test]" in l and "recall@k" in l]
    if not line:
        return None
    m = pat_t.search(line[-1])
    if not m:
        return None
    r = [float(x) for x in m.group(1).split(",")]
    mr = [float(x) for x in m.group(2).split(",")]
    nd = [float(x) for x in m.group(3).split(",")]
    buckets = {}
    dm = pat_d.findall(t)
    if dm:
        try:
            d = eval(dm[-1], {"__builtins__": {}}, {})
            for k, v in d.items():
                buckets[k] = v.get("recall10")
        except Exception:
            pass
    return {"r10": r[1], "mrr": mr[1], "ndcg": nd[1], "bk": buckets}


def summarize(names, tag):
    rows = [(n, parse(n)) for n in names]
    rows = [(n, r) for n, r in rows if r]
    print(f"\n===== {tag}（{len(rows)} 个种子）=====")
    for n, r in rows:
        print(f"  {n:<12} R@10={r['r10']:.4f}  MRR={r['mrr']:.4f}  NDCG={r['ndcg']:.4f}")
    out = {}
    for key in ("r10", "mrr", "ndcg"):
        vals = [r[key] for _, r in rows]
        out[key] = (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)
        print(f"  {key}: {out[key][0]:.4f} ± {out[key][1]:.4f}")
    for b in ("Q1_sparse", "Q2", "Q3", "Q4_dense"):
        vals = [r["bk"][b] for _, r in rows if b in r["bk"]]
        if len(vals) > 1:
            out[b] = (st.mean(vals), st.stdev(vals))
            print(f"  {b}: {st.mean(vals):.4f} ± {st.stdev(vals):.4f}")
        elif vals:
            out[b] = (vals[0], 0.0)
            print(f"  {b}: {vals[0]:.4f}")
    return out


on = summarize(runs_on, "图开")
off = summarize(runs_off, "图关")

print("\n===== 差值（图开 − 图关）=====")
for k in ("r10", "mrr", "ndcg", "Q1_sparse", "Q2", "Q3", "Q4_dense"):
    if k in on and k in off:
        d = on[k][0] - off[k][0]
        se = (on[k][1] ** 2 / 3 + off[k][1] ** 2 / 3) ** 0.5
        print(f"  {k:<10} 差 {d:+.4f}  标准误 {se:.4f}  t={d / se if se else 0:+.2f}")
