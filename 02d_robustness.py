"""Menilai ketahanan hasil paket dikondisikan terhadap asumsi pemodelan.

Menggunakan ukuran sampel dan seed analisis utama sehingga kasus dasar dapat direproduksi,
dan setiap varian dapat dibandingkan menggunakan bilangan acak yang sama. Jalankan dengan
argument ``1`` atau ``2`` untuk memproses satu bagian; biarkan tanpa argumen untuk memproses semua varian.
"""
import sys, json, time
sys.path.insert(0, "src")
from scenario import run, summarize

VARIANTS = {
    "base": {},
    "leak factor sigma 0.30": dict(f_sigma=0.30),
    "g per pack U(0.1,1.2)": dict(g_pack=("uni", 0.1, 1.2)),
    "g per pack fixed 0.4": dict(g_pack=0.4),
    "delay median 0.5 h": dict(delay=("lognorm", 0.5, 0.9)),
    "delay median 2 h": dict(delay=("lognorm", 2.0, 0.9)),
    "no door openings": dict(n_door=0.0),
    "air-conditioned vehicle (22-30 C)": dict(Tmean=("tri", 22.0, 25.0, 30.0)),
}
parts = {"1": list(VARIANTS)[:4], "2": list(VARIANTS)[4:]}
part = sys.argv[1] if len(sys.argv) > 1 else None
names = parts[part] if part else list(VARIANTS)
N, out, t0 = 4000, {}, time.time()
for name in names:
    rows = []
    for n in (8, 10, 12):
        seed = 20261225 + 100 * 1 + n          # sama dengan proses paket dikondisikan pada 02a_main_mc.py
        rows.append(float(summarize(run(n, "conditioned", N, seed=seed, over=VARIANTS[name])[0])["P_fail"]))
    out[name] = rows
    print(f"{name:36s}", [round(v, 3) for v in rows], f"{time.time()-t0:.0f}s", flush=True)
json.dump(dict(N=N, n=[8, 10, 12], rows=out), open(f"results/robustness_part{part or 'all'}.json", "w"), indent=1)

import os
if part and all(os.path.exists(f"results/robustness_part{i}.json") for i in ("1", "2")):
    rows = {}
    for i in ("1", "2"):
        rows.update(json.load(open(f"results/robustness_part{i}.json"))["rows"])
    json.dump(dict(N=N, n=[8, 10, 12], rows=rows), open("results/robustness.json", "w"), indent=1)
    print("digabungkan -> results/robustness.json")
