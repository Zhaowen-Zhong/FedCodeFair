"""汇总冷启动扫描结果：按 (cold_lr, 图开/关) 分组，打印 1/3/5 步的 Recall 与均值。"""

import glob
import io
import os
import re
import statistics as st

BASE = "/root/autodl-tmp/FedCodeFair"
pat = re.compile(r"\[cold start\] (\{.*\})")
lr_map = {"001": "0.01", "01": "0.1", "05": "0.5"}

rows = []
for f in glob.glob(os.path.join(BASE, "train_e*.log")):
    name = os.path.basename(f)[6:-4]
    m = re.match(r"e(001|01|05)(on|off)(\d+)$", name)
    if not m:
        continue
    lr, mode, seed = m.group(1), m.group(2), m.group(3)
    t = io.open(f, encoding="utf-8", errors="ignore").read()
    cs = pat.findall(t)
    if not cs:
        rows.append({"lr": lr_map[lr], "mode": mode, "seed": seed, "done": False})
        continue
    d = eval(cs[-1], {"__builtins__": {}}, {})
    rows.append({"lr": lr_map[lr], "mode": mode, "seed": seed, "done": True,
                 "r1": d[1]["recall"], "r3": d[3]["recall"], "r5": d[5]["recall"]})

print(f"{'lr':<6}{'图':<6}{'seed':<6}{'R@1':>8}{'R@3':>8}{'R@5':>8}")
for r in sorted(rows, key=lambda x: (x["lr"], x["mode"], x["seed"])):
    if not r["done"]:
        print(f"{r['lr']:<6}{r['mode']:<6}{r['seed']:<6}{'--':>8}{'--':>8}{'--':>8}")
        continue
    print(f"{r['lr']:<6}{r['mode']:<6}{r['seed']:<6}{r['r1']:>8.4f}{r['r3']:>8.4f}{r['r5']:>8.4f}")

print("\n=== 分组均值（图开 − 图关）===")
print(f"{'lr':<6}{'图开 R@5':>12}{'图关 R@5':>12}{'差值':>10}{'样本':>6}")
for lr in ("0.01", "0.1", "0.5"):
    on = [r["r5"] for r in rows if r["done"] and r["lr"] == lr and r["mode"] == "on"]
    off = [r["r5"] for r in rows if r["done"] and r["lr"] == lr and r["mode"] == "off"]
    if not on or not off:
        continue
    a, b = st.mean(on), st.mean(off)
    print(f"{lr:<6}{a:>12.4f}{b:>12.4f}{a - b:>+10.4f}{len(on)}/{len(off):<4}")
