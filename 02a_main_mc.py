"""Monte Carlo utama: risiko penyimpangan suhu produk terhadap jumlah paket gel, untuk dua strategi paket."""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np
from scenario import run, summarize

N = 4000  # Jumlah sampel Monte Carlo
DESIGNS = [4, 6, 8, 9, 10, 11, 12, 13, 14]

def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)

out = {"N": N, "rows": []}
t0 = time.time()
for si, strat in enumerate(("frozen", "conditioned")):
    for n in DESIGNS:
        rec = 80 if n == 10 else 0
        r, x = run(n, strat, N, seed=20261225 + 100 * si + n, record=rec)
        s = summarize(r)
        row = dict(strategy=strat, n_packs=n, **{k: float(v) for k, v in s.items()})
        for key in ("P_hot", "P_cold", "P_fail", "P_mkt_out"):
            row[key + "_ci"] = wilson(row[key], N)
        row.update(Tmax_med=float(np.median(r["Tmax"])), Tmax_p95=float(np.percentile(r["Tmax"], 95)),
                   Tmin_med=float(np.median(r["Tmin"])), Tmin_p05=float(np.percentile(r["Tmin"], 5)),
                   MKT_med=float(np.median(r["MKT_C"])), MKT_p95=float(np.percentile(r["MKT_C"], 95)),
                   t_above8_med=float(np.median(r["t_above8_h"])), t_above8_p95=float(np.percentile(r["t_above8_h"], 95)),
                   t_below2_med=float(np.median(r["t_below2_h"])), t_below2_p95=float(np.percentile(r["t_below2_h"], 95)),
                   excess_h_med=[float(np.median(e)) for e in r["excess_h"]],
                   excess_h_p95=[float(np.percentile(e, 95)) for e in r["excess_h"]],
                   energy_closure_max=float(np.abs(r["closure"]).max()), UA_med=float(np.median(r["UA"])))
        out["rows"].append(row)
        if n == 10:
            np.savez_compressed(f"results/traj_{strat}_n10.npz", t_h=r["traj"]["t_h"], Ta=r["traj"]["Ta"],
                                Tc=r["traj"]["Tc"], Tamb=r["traj"]["Tamb"], trip_h=x["trip_h"][:rec])
            np.savez_compressed(f"results/samples_{strat}_n10.npz", Tmax=r["Tmax"], Tmin=r["Tmin"], MKT=r["MKT_C"],
                                **{k: v for k, v in x.items()})
        print(f"{strat:11s} n={n:2d}  P_hot {row['P_hot']:.3f}  P_cold {row['P_cold']:.3f}  P_fail {row['P_fail']:.3f} "
              f"[{row['P_fail_ci'][0]:.3f},{row['P_fail_ci'][1]:.3f}]  P_MKT_out {row['P_mkt_out']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open("results/main_mc.json", "w"), indent=1)
