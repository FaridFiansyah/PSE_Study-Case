"""Peta keputusan (paket dikondisikan) dan nilai mengetahui kopling paket dengan kompartemen g."""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np
from scenario import run, summarize

out = {}
t0 = time.time()
ns = [6, 8, 10, 12, 14]
out["map_Tmean"] = {"Tmean": [28, 31, 34, 37], "n": ns, "P_fail": [], "P_hot": [], "P_cold": []}
for Tm in out["map_Tmean"]["Tmean"]:
    rows = [summarize(run(n, "conditioned", 1500, seed=777 + n, over=dict(Tmean=float(Tm)))[0]) for n in ns]
    for key in ("P_fail", "P_hot", "P_cold"):
        out["map_Tmean"][key].append([float(r[key]) for r in rows])
    print("Tmean", Tm, [round(r["P_fail"], 3) for r in rows], f"{time.time()-t0:.0f}s", flush=True)
out["map_delay"] = {"delay_h": [0, 2, 4, 8], "n": ns, "P_fail": [], "P_hot": [], "P_cold": []}
for d in out["map_delay"]["delay_h"]:
    rows = [summarize(run(n, "conditioned", 1500, seed=888 + n, over=dict(delay=float(d)))[0]) for n in ns]
    for key in ("P_fail", "P_hot", "P_cold"):
        out["map_delay"][key].append([float(r[key]) for r in rows])
    print("delay", d, [round(r["P_fail"], 3) for r in rows], f"{time.time()-t0:.0f}s", flush=True)
ng = [4, 6, 8, 10, 12, 14]
out["cond_g"] = {"g": [0.3, 0.5, 0.7], "n": ng, "P_fail": [], "P_hot": [], "P_cold": []}
for g in out["cond_g"]["g"]:
    rows = [summarize(run(n, "conditioned", 2000, seed=999 + n, over=dict(g_pack=float(g)))[0]) for n in ng]
    for key in ("P_fail", "P_hot", "P_cold"):
        out["cond_g"][key].append([float(r[key]) for r in rows])
    print("g", g, [round(r["P_fail"], 3) for r in rows], f"{time.time()-t0:.0f}s", flush=True)
json.dump(out, open("results/maps.json", "w"), indent=1)
