import io
import os
import re
import statistics as st

pat = re.compile(r"\[cold start\] (\{.*\})")
BASE = "/root/autodl-tmp/FedCodeFair"
rows = {}
for a in ("graph", "global", "none"):
    vals = []
    for s in (42, 43, 44):
        p = os.path.join(BASE, "train_cs40_%s_s%d.log" % (a, s))
        if not os.path.isfile(p):
            continue
        m = pat.findall(io.open(p, encoding="utf-8", errors="ignore").read())
        if not m:
            continue
        d = eval(m[-1], {"__builtins__": {}}, {})
        vals.append(d[1]["recall"])
    if vals:
        rows[a] = vals
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        print("%-8s %s  mean=%.4f sd=%.4f" % (a, " ".join("%.4f" % v for v in vals), st.mean(vals), sd))
