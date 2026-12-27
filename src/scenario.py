"""Kasus aplikasi kotak pengiriman EPS dengan paket gel dalam kondisi mirip Jakarta.
Semua distribusi berikut merupakan asumsi kecuali sumbernya disebutkan dalam komentar."""
import numpy as np
from coldbox import make_params, simulate, h_of_T, C_ICE, LF0

# desain (asumsi): EPS 30 mm, rongga 36x26x26 cm, paket gel 0,3 kg
BOX_BASE = dict(name="EPS-30mm", inn=(0.36, 0.26, 0.26), t_ins=0.03, pack_L=0.3, pack_kg=0.3,
                liner_mm=0.0, V_load_L=2.0)
BOX_BASE["ext"] = tuple(x + 2 * BOX_BASE["t_ins"] for x in BOX_BASE["inn"])
F_MEDIAN = 1.127        # rata-rata faktor kebocoran per kotak yang dikalibrasi pada 3 kotak PU WHO (01_validate_who.py)
NOMINAL_TRIP_H = 9.0    # durasi perjalanan yang dilaporkan dalam ringkasan Enseval.
E_DOORS = 5

DEFAULTS = dict(
    k=("tri", 0.034, 0.038, 0.044),     # Konduktivitas EPS (W/m/K); rentang: KS 0.036-0.043, OpenLearn 0.030-0.040, SEAI 0.035-0.038.
    f_sigma=0.15,                       # Sebaran lognormal faktor kebocoran; SD teramati 0.03 pada tiga kotak PU, diperluas untuk ekstrapolasi.
    rho_f=("uni", 15.0, 25.0),          # kg/m3 EPS
    h_in=("uni", 2.0, 8.0), h_out=("uni", 5.0, 15.0),
    g_pack=("uni", 0.2, 0.8),           # Kopling paket ke kompartemen (W/K per paket); belum divalidasi.
    LF=("uni", 250e3, 334e3),           # kalor laten efektif paket gel termasuk selongsong (J/kg)
    m_load=("uni", 1.0, 3.0), cp_load=("uni", 2000.0, 3500.0),
    Tmean=("tri", 26.0, 31.0, 38.0),    # suhu rata-rata ruang muatan; suhu harian tertinggi Jakarta 30-33 C, malam 22-25 C (+pemanasan kendaraan yang diasumsikan)
    Tamp=("uni", 1.0, 4.0),
    T_air0=("norm", 5.0, 1.0), T_foam0=("uni", 24.0, 32.0),
    delay=("lognorm", 1.0, 0.9),        # jam, median / sigma; dibatasi hingga 12 jam
    n_door=2.0, door_dur=("uni", 60.0, 300.0), door_G=("uni", 0.5, 2.0),
    T_frozen=("norm", -18.0, 2.0),      # freezer -18 C (ringkasan Enseval); sebaran diasumsikan
    cond_frac=("uni", 0.0, 0.3),        # paket dikondisikan: 0 C dengan 0-30 % mencair
)

def draw(spec, rng, N):
    if np.ndim(spec) == 0:
        return np.full(N, float(spec))
    kind = spec[0]
    if kind == "uni": return rng.uniform(spec[1], spec[2], N)
    if kind == "tri": return rng.triangular(spec[1], spec[2], spec[3], N)
    if kind == "norm": return rng.normal(spec[1], spec[2], N)
    if kind == "lognorm": return rng.lognormal(np.log(spec[1]), spec[2], N)
    raise ValueError(kind)

def sample(N, rng, n_packs, strategy, over=None):
    S = dict(DEFAULTS); S.update(over or {})
    x = {k: draw(S[k], rng, N) for k in ("k", "rho_f", "h_in", "h_out", "g_pack", "LF", "m_load", "cp_load",
                                          "Tmean", "Tamp", "T_air0", "T_foam0", "delay", "door_G")}
    x["f"] = F_MEDIAN * np.exp(rng.normal(0.0, S["f_sigma"], N))
    x["T_air0"] = np.clip(x["T_air0"], 2.5, 7.5)
    x["delay"] = np.minimum(x["delay"], 12.0)
    x["trip_h"] = NOMINAL_TRIP_H + x["delay"]
    x["phase"] = rng.uniform(0, 2 * np.pi, N)
    nd = np.minimum(rng.poisson(S["n_door"], N), E_DOORS)
    start = rng.uniform(0, 1, (N, E_DOORS)) * x["trip_h"][:, None] * 3600.0
    dur = draw(S["door_dur"], rng, N * E_DOORS).reshape(N, E_DOORS)
    off = np.arange(E_DOORS)[None, :] >= nd[:, None]
    start[off], dur[off] = 1e12, 0.0
    if strategy == "frozen":
        x["T_pack0"] = draw(S["T_frozen"], rng, N)
        h0 = C_ICE * x["T_pack0"]
    else:
        x["cond_frac"] = draw(S["cond_frac"], rng, N)
        h0 = x["cond_frac"] * x["LF"]
    P = make_params(N, k=x["k"], f=x["f"], rho_f=x["rho_f"], cp_f=1300.0, h_in=x["h_in"], h_out=x["h_out"],
                    G=n_packs * x["g_pack"], LF=x["LF"], C_load=x["m_load"] * x["cp_load"],
                    Tamb_mean=x["Tmean"], Tamb_amp=x["Tamp"], Tamb_phase=x["phase"],
                    T_air0=x["T_air0"], T_foam0=x["T_foam0"], h0=h0, trip_h=x["trip_h"],
                    door_G=x["door_G"], door_start=start, door_dur=dur)
    return P, x

def run(n_packs, strategy, N, seed, over=None, dt=5.0, n_cells=3, record=0, t_end_h=21.0):
    rng = np.random.default_rng(seed)
    box = dict(BOX_BASE, n_packs=n_packs)
    P, x = sample(N, rng, n_packs, strategy, over)
    r = simulate(box, P, dt=dt, t_end_h=t_end_h, n_cells=n_cells, stats=True, record=record)
    return r, x

def summarize(r):
    hot = r["Tmax"] > 8.0
    cold = r["Tmin"] < 2.0
    mkt_out = (r["MKT_C"] > 8.0) | (r["MKT_C"] < 2.0)
    return dict(P_hot=hot.mean(), P_cold=cold.mean(), P_fail=(hot | cold).mean(), P_mkt_out=mkt_out.mean())
