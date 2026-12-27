"""Sensitivitas global (dari sampel Monte Carlo utama), verifikasi numerik, dan ketahanan terhadap asumsi."""
import sys, json, time
sys.path.insert(0, "src")
import numpy as np
from scipy.stats import spearmanr
from scenario import run, summarize, BOX_BASE, make_params, simulate, h_of_T
import scenario
out = {}
t0 = time.time()

# ---------- sensitivitas global, n=10, kedua strategi (menggunakan sampel tersimpan; tidak menjalankan simulasi baru)
INPUTS = ["k", "f", "rho_f", "h_in", "h_out", "g_pack", "LF", "m_load", "cp_load", "Tmean", "Tamp", "T_air0",
          "T_foam0", "delay", "door_G"]
def first_order(xv, y, bins=20):
    q = np.quantile(xv, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, xv, side="right") - 1, 0, bins - 1)
    means = np.array([y[idx == b].mean() for b in range(bins)]); cnt = np.array([(idx == b).sum() for b in range(bins)])
    return float((cnt * (means - y.mean()) ** 2).sum() / len(y) / y.var())
out["sensitivity"] = {}
for strat in ("conditioned", "frozen"):
    d = np.load(f"results/samples_{strat}_n10.npz")
    fail = ((d["Tmax"] > 8) | (d["Tmin"] < 2)).astype(float)
    S = {}
    for name in INPUTS:
        xv = d[name]
        S[name] = dict(rho_Tmax=float(spearmanr(xv, d["Tmax"])[0]), rho_Tmin=float(spearmanr(xv, d["Tmin"])[0]),
                       S1_Tmax=first_order(xv, d["Tmax"]), S1_Tmin=first_order(xv, d["Tmin"]), S1_fail=first_order(xv, fail))
    out["sensitivity"][strat] = S
    top = sorted(S.items(), key=lambda kv: -kv[1]["S1_Tmax"])[0:5]
    print(strat, "top first-order (Tmax):", [(k, round(v["S1_Tmax"], 2)) for k, v in top])
    topm = sorted(S.items(), key=lambda kv: -kv[1]["S1_Tmin"])[0:5]
    print(strat, "top first-order (Tmin):", [(k, round(v["S1_Tmin"], 2)) for k, v in topm], flush=True)

# ---------- V3 konvergensi numerik (sampel yang sama, dt lebih kecil dan sel busa lebih banyak)
print("\n== V3 grid convergence (n=10 conditioned, 1500 samples) ==")
conv = {}
for label, dt, nc in [("dt5_nc3 (production)", 5.0, 3), ("dt2.5_nc6", 2.5, 6), ("dt1_nc10", 1.0, 10)]:
    r, x = run(10, "conditioned", 1500, seed=31337, dt=dt, n_cells=nc)
    s = summarize(r)
    conv[label] = dict(P_fail=float(s["P_fail"]), Tmax_med=float(np.median(r["Tmax"])), Tmin_med=float(np.median(r["Tmin"])))
    print(label, {k: round(v, 4) for k, v in conv[label].items()}, f"{time.time()-t0:.0f}s", flush=True)
out["V3_convergence"] = conv

# ---------- V4 konvergensi Monte Carlo dan reproduktibilitas
print("\n== V4 MC convergence (n=10 conditioned) ==")
d = np.load("results/samples_conditioned_n10.npz")
fail = ((d["Tmax"] > 8) | (d["Tmin"] < 2))
rng = np.random.default_rng(5)
mc = {}
for n in (250, 500, 1000, 2000, 4000):
    p = fail[:n].mean(); se = np.sqrt(p * (1 - p) / n)
    mc[n] = dict(P_fail=float(p), se=float(se))
    print(n, round(float(p), 4), "+/-", round(float(1.96 * se), 4))
r2, _ = run(10, "conditioned", 4000, seed=424242)
mc["independent_seed_P_fail"] = float(summarize(r2)["P_fail"])
print("independent seed, N=4000:", round(mc["independent_seed_P_fail"], 4), "vs", round(float(fail.mean()), 4))
out["V4_mc"] = mc

# ---------- V5/V6 kasus pembatas analitik (deterministik, N=1)
print("\n== V5/V6 analytic checks ==")
box = dict(BOX_BASE, n_packs=10)
A_in = 2 * (0.36 * 0.26 * 2 + 0.26 * 0.26); A_m_geo = None
from coldbox import area
A_in, A_out = area(box["inn"]), area(box["ext"]); A_m = np.sqrt(A_in * A_out)
k, f, hin, hout, G, Tamb = 0.038, 1.0, 4.0, 8.0, 4.0, 30.0
UAt = 1 / (1 / (hin * A_in) + box["t_ins"] / (k * f * A_m) + 1 / (hout * A_out))
T_plateau_theory = UAt * Tamb / (UAt + G)
P = make_params(1, k=k, f=f, rho_f=20.0, cp_f=1300.0, h_in=hin, h_out=hout, G=G, LF=334e3, C_load=5000.0,
                Tamb_mean=Tamb, T_air0=5.0, T_foam0=Tamb, h0=0.0, trip_h=99.0)
r = simulate(box, P, dt=5.0, t_end_h=3.0, n_cells=3, record=1, rec_every_s=60.0)
T_sim = float(r["traj"]["Ta"][-1, 0])
print(f"V5 plateau with ice present: theory {T_plateau_theory:.3f} C | simulated {T_sim:.3f} C | diff {T_sim-T_plateau_theory:+.3f} K")
P = make_params(1, k=k, f=f, rho_f=20.0, cp_f=1300.0, h_in=hin, h_out=hout, G=0.0, LF=334e3, C_load=5000.0,
                Tamb_mean=Tamb, T_air0=5.0, T_foam0=Tamb, h0=0.0, trip_h=99.0)
r = simulate(box, P, dt=5.0, t_end_h=24.0, n_cells=3, record=1, rec_every_s=600.0)
T_end = float(r["traj"]["Ta"][-1, 0])
print(f"V6 no pack, 24 h: air/payload -> ambient: simulated {T_end:.3f} C vs ambient {Tamb} C")
out["V5_plateau"] = dict(theory=float(T_plateau_theory), sim=T_sim)
out["V6_no_pack"] = dict(sim_end=T_end, ambient=Tamb)

json.dump(out, open("results/verification_sensitivity.json", "w"), indent=1)
