"""Validasi model termal terhadap nilai lembar data WHO PQS (umur dingin / sejuk / hangat)."""
import csv, sys, json
import numpy as np
sys.path.insert(0, "src")
from coldbox import make_params, simulate, h_of_T, LF0, C_W
import reference_bdf as ref

def load():
    out = []
    for r in csv.DictReader(open("data/who_boxes.csv")):
        m = lambda k: float(r[k]) / 1000
        box = dict(name=r["id"], ext=(m("ext_L_mm"), m("ext_W_mm"), m("ext_H_mm")),
                   inn=(m("int_L_mm"), m("int_W_mm"), m("int_H_mm")), t_ins=m("ins_mm"),
                   n_packs=int(r["n_packs"]), pack_L=float(r["pack_L"]), pack_kg=float(r["pack_L"]), liner_mm=4.0)
        obs = dict(cold=float(r["cold_life_h"]), warm=float(r["warm_life_h"]), cool=float(r["cool_life_h"]))
        out.append((box, obs))
    return out

DT, NC = 30.0, 8
def life(box, test, f, T_pack0=-20.0, **kw):
    f = np.atleast_1d(np.asarray(f, float)); N = len(f)
    if test == "cold":
        P = make_params(N, f=f, T_air0=43, T_foam0=43, Tamb_mean=43, h0=h_of_T(T_pack0, LF0), **kw); ev, T = ("up", 10.0), 260
    elif test == "cool":
        P = make_params(N, f=f, T_air0=43, T_foam0=43, Tamb_mean=43, h0=h_of_T(5.0, LF0), **kw); ev, T = ("up", 20.0), 160
    else:
        P = make_params(N, f=f, T_air0=18, T_foam0=18, Tamb_mean=-20, h0=h_of_T(18.0, LF0), **kw); ev, T = ("down", 0.0), 160
    r = simulate(box, P, dt=DT, t_end_h=T, n_cells=NC, event=ev)
    return r["t_event_h"], r["closure"]

boxes = load()
res = {}
# ---- V1 regresi terhadap pemecah BDF referensi independen (paket pada -25 C, f=1)
print("== V1 regression vs reference BDF solver (cold life, -25 C packs, f=1) ==")
for box, obs in boxes:
    b = ref.Box(box["name"], box["ext"], box["inn"], box["t_ins"], box["n_packs"], box["pack_L"])
    cl_ref = ref.cold_life_h(*[ref.simulate(b, ref.Params(), t_end_h=200, dt_s=300)[k] for k in ("t_h", "T_air")])
    cl_new = life(box, "cold", 1.0, T_pack0=-25.0)[0][0]
    print(f"{box['name']}: BDF {cl_ref:7.2f} h | vectorised {cl_new:7.2f} h | diff {100*(cl_new-cl_ref)/cl_ref:+.2f}%")
    res.setdefault("V1", {})[box["name"]] = dict(bdf=float(cl_ref), vec=float(cl_new))

# ---- Tingkat 1: tanpa kalibrasi (f=1), paket pada -20 C (batas atas rentang paket es dalam spesifikasi E004/CB01.3)
grid = np.linspace(0.9, 1.7, 33)
print("\n== Tier 1: zero-fit cold life (f=1, packs -20 C) and per-box calibrated factor ==")
fcal = {}
for box, obs in boxes:
    cl, clos = life(box, "cold", grid)
    f_i = float(np.interp(obs["cold"], cl[::-1], grid[::-1]))   # umur dingin menurun seiring bertambahnya f
    fcal[box["name"]] = f_i
    zf = float(np.interp(1.0, grid, cl))
    print(f"{box['name']}: observed {obs['cold']:7.2f} | zero-fit {zf:7.2f} ({100*(zf-obs['cold'])/obs['cold']:+5.1f}%) | f_cal {f_i:.3f} | energy closure max {np.abs(clos).max():.1e}")
    res.setdefault("tier1", {})[box["name"]] = dict(obs=obs["cold"], zero_fit=zf, f_cal=f_i)
fs = np.array(list(fcal.values()))
print(f"per-box factors: mean {fs.mean():.3f}, sd {fs.std(ddof=1):.3f}")
res["f_mean"], res["f_sd"] = float(fs.mean()), float(fs.std(ddof=1))

# ---- Tingkat 2: kalibrasi pada E004-025, keluarkan dua kotak lainnya untuk pengujian
f25 = fcal["E004-025"]
print(f"\n== Tier 2: f calibrated on E004-025 only (f={f25:.3f}); cold life of held-out boxes ==")
for box, obs in boxes:
    cl = life(box, "cold", f25)[0][0]
    print(f"{box['name']}: observed {obs['cold']:7.2f} | predicted {cl:7.2f} ({100*(cl-obs['cold'])/obs['cold']:+5.1f}%)")
    res.setdefault("tier2", {})[box["name"]] = dict(obs=obs["cold"], pred=float(cl))

# ---- Tingkat 3: umur sejuk dan umur hangat (rezim fisika berbeda), menggunakan f dari umur dingin keluarga yang SAMA
print("\n== Tier 3: hold-out tests the model was NOT calibrated on (f = 1.0 / f_cal_E004-025 / f_cal_own) ==")
for test in ("cool", "warm"):
    for box, obs in boxes:
        row = []
        for f in (1.0, f25, fcal[box["name"]]):
            row.append(float(life(box, test, f)[0][0]))
        print(f"{test:4s} {box['name']}: observed {obs[test]:6.2f} | f=1: {row[0]:6.2f} ({100*(row[0]-obs[test])/obs[test]:+5.1f}%) | f25: {row[1]:6.2f} ({100*(row[1]-obs[test])/obs[test]:+5.1f}%) | own f: {row[2]:6.2f} ({100*(row[2]-obs[test])/obs[test]:+5.1f}%)")
        res.setdefault("tier3_" + test, {})[box["name"]] = dict(obs=obs[test], f1=row[0], f25=row[1], fown=row[2])

# ---- sensitivitas umur dingin E004-025 (f=1) terhadap input yang diasumsikan
box0, obs0 = boxes[0]
print("\n== Sensitivity of E004-025 cold life (f=1) to assumed inputs ==")
base = life(box0, "cold", 1.0)[0][0]
sens = {}
for label, kw in [("k_foam 0.020", dict(k=0.020)), ("k_foam 0.026", dict(k=0.026)), ("h_out 5", dict(h_out=5.0)), ("h_out 15", dict(h_out=15.0)),
                  ("G_pack 3", dict(G=3.0)), ("G_pack 20", dict(G=20.0)), ("foam cp x2", dict(cp_f=2800.0)), ("foam rho 60", dict(rho_f=60.0))]:
    v = float(life(box0, "cold", 1.0, **kw)[0][0]); sens[label] = v
    print(f"{label:14s}: {v:7.2f} h ({100*(v-base)/base:+5.1f}%)")
for Tp in (-25.0, -10.0, -5.0):
    v = float(life(box0, "cold", 1.0, T_pack0=Tp)[0][0]); sens[f"pack {Tp} C"] = v
    print(f"{'pack '+str(Tp)+' C':14s}: {v:7.2f} h ({100*(v-base)/base:+5.1f}%)")
res["sens_cold_E004-025"] = dict(base=float(base), **sens)
json.dump(res, open("results/validation_who.json", "w"), indent=1)
