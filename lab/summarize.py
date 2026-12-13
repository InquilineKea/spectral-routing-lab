import json, sys
import numpy as np
from collections import defaultdict
R = json.load(open("results/tasks_all.json"))
def agg(rows, keys):
    o = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r])
        o[k] = (v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, len(v))
    return o
def table(kind, groupf, keys):
    g = defaultdict(list)
    for r in R:
        if r["kind"] == kind: g[groupf(r)].append(r)
    print("\n##", kind); print("%-42s" % "group", " ".join("%-14s" % k[-14:] for k in keys))
    for k in sorted(g, key=str):
        a = agg(g[k], keys); print("%-42s" % str(k), " ".join("%5.2f±%.2f(%d) " % a[x] for x in keys))
if __name__ == "__main__":
    for rd in ["motor", "memory"]:
        K = [f"{rd}_{m}" for m in ["wm", "dist", "leak_uncued", "leak_distr", "stay", "switch", "intrusion", "gen_ctx", "gen_range", "gen_dist"]]
        table("main", lambda r: r["pol"], K)
        table("ablate", lambda r: (r["pol"][:12], "+".join(r["ctrl"]["use"])), K)
        table("lag", lambda r: r["ctrl"]["lag"], K)
    table("main", lambda r: r["pol"], ["visual_enc_tgt", "memory_enc_tgt", "memory_delay_tgt", "motor_delay_tgt", "motor_resp_tgt", "fc_within", "fc_between", "meanE"])
    K = ["motor_resp_tgt", "memory_resp_tgt", "motor_leak_uncued", "motor_leak_distr", "meanE"]
    table("sweep", lambda r: (r["pol"][:14], r["net"]["G"], r["ctrl"]["gain"]), K)
