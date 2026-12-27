"""Model termal tervektorisasi untuk kotak berinsulasi pasif dengan paket pendingin berperubahan fase.

Node per sampel: udara kompartemen + muatan (dikecilkan), dinding busa 1-D (n_cells), dan paket pendingin (metode entalpi).
Euler eksplisit; banyak sampel parameter diintegrasikan secara simultan menggunakan NumPy.
Setiap parameter yang tidak diambil dari lembar data merupakan asumsi yang diberikan pemanggil.
"""
import numpy as np

LF0, C_ICE, C_W, R = 334e3, 2100.0, 4180.0, 8.314462618   # Sifat air dan tetapan gas universal.
EA_LIST = (50e3, 83.144e3, 100e3)                           # J/mol; energi aktivasi ilustratif untuk metrik degradasi.
T_REF_K = 278.15                                            # Referensi 5 C untuk metrik waktu ekuivalen


def area(d):
    L, W, H = d
    return 2 * (L * W + L * H + W * H)


def T_of_h(h, LF):
    return np.where(h < 0.0, h / C_ICE, np.where(h <= LF, 0.0, (h - LF) / C_W))


def h_of_T(T, LF, liquid_frac=0.0):
    T = np.asarray(T, float)
    return np.where(T < 0, C_ICE * T, np.where(T > 0, LF + C_W * T, liquid_frac * LF))


def make_params(N, **kw):
    one = lambda v: np.full(N, v, float) if np.ndim(v) == 0 else np.asarray(v, float)
    d = dict(k=0.023, f=1.0, rho_f=40.0, cp_f=1400.0, h_in=4.0, h_out=8.0, G=8.0, LF=LF0,
             C_load=0.0, Tamb_mean=43.0, Tamb_amp=0.0, Tamb_phase=0.0,
             T_air0=43.0, T_foam0=43.0, h0=-C_ICE * 20.0, trip_h=1e9, door_G=0.0)
    d.update(kw)
    out = {k: one(v) for k, v in d.items() if k not in ("door_start", "door_dur")}
    for key in ("door_start", "door_dur"):
        if key in kw and kw[key] is not None:
            out[key] = np.asarray(kw[key], float)
    return out


def simulate(box, P, dt=10.0, t_end_h=22.0, n_cells=3, event=None, stats=False,
             record=0, rec_every_s=60.0, stat_every_s=60.0):
    N = len(P["k"])
    A_in, A_out = area(box["inn"]), area(box["ext"])
    A_m = np.sqrt(A_in * A_out)
    nc, dx = n_cells, box["t_ins"] / n_cells
    k = P["k"] * P["f"]
    Kc = k * A_m / dx
    Kin = 1.0 / (1.0 / (P["h_in"] * A_in) + dx / (2 * k * A_m))
    Kout = 1.0 / (1.0 / (P["h_out"] * A_out) + dx / (2 * k * A_m))
    Cf = P["rho_f"] * P["cp_f"] * A_m * dx
    V_air = max(np.prod(box["inn"]) - box["n_packs"] * box["pack_L"] / 1000.0 - box.get("V_load_L", 0.0) / 1000.0, 0.0)
    C_liner = A_in * box.get("liner_mm", 4.0) / 1000.0 * 950.0 * 1900.0
    Cair = V_air * 1.2 * 1005.0 + C_liner + P["C_load"]
    m_c = box["n_packs"] * box["pack_kg"]
    G, LF = P["G"], P["LF"]
    doors = "door_start" in P
    # pemeriksaan stabilitas skema eksplisit
    g_open = P["door_G"].max() if doors else 0.0
    if dt > 0.9 * min((Cf / (2 * Kc)).min(), (Cair / (Kin + G + g_open)).min()):
        raise ValueError("dt terlalu besar untuk stabilitas eksplisit")
    if dt * (G * (1 / Cair + 1 / (m_c * C_ICE))).max() > 0.9:
        raise ValueError("dt terlalu besar untuk kopling udara-paket")

    Ta = P["T_air0"].copy()
    Tf = np.repeat(P["T_foam0"][:, None], nc, axis=1)
    h = P["h0"].copy()
    Ta0, Tf0, h0 = Ta.copy(), Tf.copy(), h.copy()
    nsteps = int(round(t_end_h * 3600 / dt))
    trip_s = P["trip_h"] * 3600.0
    if event:
        kind, limit = event
        armed = np.zeros(N, bool)
        t_ev = np.full(N, np.nan)
    if stats:
        tmax, tmin = Ta.copy(), Ta.copy()
        t_ab, t_be = np.zeros(N), np.zeros(N)
        S_mkt, W = np.zeros(N), np.zeros(N)
        ex = np.zeros((len(EA_LIST), N))
        se = max(int(round(stat_every_s / dt)), 1)
    if record:
        re = max(int(round(rec_every_s / dt)), 1)
        rec_t, rec_Ta, rec_Tc, rec_Tamb = [], [], [], []
    Qb = np.zeros(N)
    for s in range(nsteps):
        t = s * dt
        Tamb = P["Tamb_mean"] + P["Tamb_amp"] * np.sin(2 * np.pi * t / 86400.0 + P["Tamb_phase"])
        Tc = T_of_h(h, LF)
        q_pack = G * (Ta - Tc)
        q_open = 0.0
        if doors:
            op = ((t >= P["door_start"]) & (t < P["door_start"] + P["door_dur"])).any(axis=1)
            q_open = P["door_G"] * op * (Tamb - Ta)
        q_in = Kin * (Tf[:, 0] - Ta)
        dTa = (q_in - q_pack + q_open) / Cair
        Q = Kc[:, None] * (Tf[:, :-1] - Tf[:, 1:])
        dTf = np.zeros_like(Tf)
        dTf[:, :-1] -= Q
        dTf[:, 1:] += Q
        dTf[:, 0] -= q_in
        q_out = Kout * (Tamb - Tf[:, -1])
        dTf[:, -1] += q_out
        dTf /= Cf[:, None]
        Ta_prev = Ta
        Ta = Ta + dt * dTa
        Tf = Tf + dt * dTf
        h = h + dt * q_pack / m_c
        Qb += dt * (q_out + q_open)
        if event:
            if kind == "up":
                armed |= Ta < limit
                hit = armed & (Ta >= limit) & np.isnan(t_ev)
            else:
                armed |= Ta > limit
                hit = armed & (Ta <= limit) & np.isnan(t_ev)
            if hit.any():
                frac = (limit - Ta_prev[hit]) / (Ta[hit] - Ta_prev[hit])
                t_ev[hit] = (t + frac * dt) / 3600.0
        if stats:
            m = (t + dt) <= trip_s
            tmax = np.where(m, np.maximum(tmax, Ta), tmax)
            tmin = np.where(m, np.minimum(tmin, Ta), tmin)
            t_ab += dt * (m & (Ta > 8.0)) / 3600.0
            t_be += dt * (m & (Ta < 2.0)) / 3600.0
            if (s + 1) % se == 0:
                w = se * dt * m
                TK = Ta + 273.15
                S_mkt += w * np.exp(-EA_LIST[1] / (R * TK))
                W += w
                TKc = np.maximum(Ta, 5.0) + 273.15
                for j, Ea in enumerate(EA_LIST):
                    ex[j] += w / 3600.0 * (np.exp(Ea / R * (1 / T_REF_K - 1 / TKc)) - 1.0)
        if record and (s % re == 0):
            rec_t.append(t / 3600.0)
            rec_Ta.append(Ta[:record].copy())
            rec_Tc.append(Tc[:record].copy())
            rec_Tamb.append(np.asarray(Tamb)[:record].copy())
    dE = Cair * (Ta - Ta0) + (Cf[:, None] * (Tf - Tf0)).sum(axis=1) + m_c * (h - h0)
    out = dict(closure=(Qb - dE) / np.maximum(np.abs(dE), 1.0), UA=k * A_m / box["t_ins"], Ta_end=Ta)
    if event:
        out["t_event_h"] = t_ev
    if stats:
        out.update(Tmax=tmax, Tmin=tmin, t_above8_h=t_ab, t_below2_h=t_be,
                   MKT_C=(EA_LIST[1] / R) / (-np.log(np.maximum(S_mkt / np.maximum(W, 1e-9), 1e-300))) - 273.15,
                   excess_h=ex)
    if record:
        out["traj"] = dict(t_h=np.array(rec_t), Ta=np.array(rec_Ta), Tc=np.array(rec_Tc), Tamb=np.array(rec_Tamb))
    return out
