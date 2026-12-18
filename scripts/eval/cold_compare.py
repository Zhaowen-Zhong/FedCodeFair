import glob
import io
import os
import re

BASE = "/root/autodl-tmp/FedCodeFair"
pat = re.compile(r"\[cold start\] (\{.*\})")

groups = {
    "global 先验": ["mG42", "mG43", "mG44"],
    "graph 先验": ["mGra42", "mGra43", "mGra44"],
    "无先验(图关)": ["e01off42", "e01off43", "e01off44"],
    "图开(旧)": ["e01on42", "e01on43", "e01on44"],
}

print(f"{'方法':<14}{'run':<10}{'R@1':>8}{'R@3':>8}{'R@5':>8}")
summary = {}
for tag, names in groups.items():
    vals = {"r1": [], "r3": [], "r5": []}
    for n in names:
        p = os.path.join(BASE, f"train_{n}.log")
        if not os.path.isfile(p):
            continue
        t = io.open(p, encoding="utf-8", errors="ignore").read()
        cs = pat.findall(t)
        if not cs:
            print(f"{tag:<14}{n:<10}{'--':>8}{'--':>8}{'--':>8}")
            continue
        d = eval(cs[-1], {"__builtins__": {}}, {})
        r1, r3, r5 = d[1]["recall"], d[3]["recall"], d[5]["recall"]
        vals["r1"].append(r1)
        vals["r3"].append(r3)
        vals["r5"].append(r5)
        print(f"{tag:<14}{n:<10}{r1:>8.4f}{r3:>8.4f}{r5:>8.4f}")
    if vals["r5"]:
        import statistics as st
        summary[tag] = {k: (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) for k, v in vals.items()}

print()
print(f"{'方法':<14}{'R@1 (mean±sd)':>22}{'R@5 (mean±sd)':>22}")
for tag, s in summary.items():
    print(f"{tag:<14}{s['r1'][0]:>10.4f} ± {s['r1'][1]:<8.4f}{s['r5'][0]:>10.4f} ± {s['r5'][1]:<8.4f}")
