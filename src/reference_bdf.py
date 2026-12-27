"""Model termal kotak dingin pasif (gaya WHO PQS E004).

Node: udara kompartemen (+ pelapis bagian dalam), dinding busa 1-D (N sel), dan paket es/air (metode entalpi).
Parameter yang ditandai sebagai asumsi tidak berasal dari lembar data WHO.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

LF, C_ICE, C_W = 334e3, 2100.0, 4180.0   # Sifat air/es (J/kg, J/kg/K); sumber tidak ditentukan.

@dataclass
class Box:
    name: str
    ext: tuple      # (L, W, H) m   -- lembar data
    inn: tuple      # (L, W, H) m   -- lembar data
    t_ins: float    # m             -- lembar data
    n_packs: int    # lembar data
    pack_L: float   # liter per paket, lembar data; massa diasumsikan 1 kg/L

@dataclass
class Params:                      # Asumsi kecuali dinyatakan lain.
    k_foam: float = 0.023          # W/m/K; nilai PU tipikal yang diasumsikan, sumber tidak ditentukan.
    rho_foam: float = 40.0         # kg/m3
    cp_foam: float = 1400.0        # J/kg/K
    h_in: float = 4.0              # W/m2/K lapisan film dalam
    h_out: float = 8.0             # W/m2/K lapisan film luar (termasuk radiasi)
    G_pack: float = 8.0            # W/K paket<->udara
    liner_mm: float = 4.0          # Ketebalan pelapis PE
    rho_pe: float = 950.0
    cp_pe: float = 1900.0
    ua_factor: float = 1.0         # mengalikan k_foam (tepi, celah tutup, jembatan)
    n_cells: int = 8

def area(d):
    L, W, H = d
    return 2 * (L * W + L * H + W * H)

def pack_T(h):
    return np.where(h < 0, h / C_ICE, np.where(h <= LF, 0.0, (h - LF) / C_W))

def simulate(box, p, T_amb=43.0, T_box0=43.0, T_pack0=-25.0, t_end_h=260.0, dt_s=300.0):
    A_in, A_out = area(box.inn), area(box.ext)
    A_m = np.sqrt(A_in * A_out)
    k = p.k_foam * p.ua_factor
    N = p.n_cells
    dx = box.t_ins / N
    Kc = k * A_m / dx
    K_in = 1.0 / (1.0 / (p.h_in * A_in) + dx / (2 * k * A_m))
    K_out = 1.0 / (1.0 / (p.h_out * A_out) + dx / (2 * k * A_m))
    C_f = p.rho_foam * p.cp_foam * A_m * dx
    V_air = np.prod(box.inn) - box.n_packs * box.pack_L / 1000.0
    C_air = max(V_air, 0.0) * 1.2 * 1005.0 + A_in * p.liner_mm / 1000 * p.rho_pe * p.cp_pe
    m_c = box.n_packs * box.pack_L  # kg

    def rhs(t, y):
        Ta, Tf, h = y[0], y[1:1 + N], y[-1]
        Tc = float(pack_T(h))
        q_pack = p.G_pack * (Ta - Tc)
        dTa = (K_in * (Tf[0] - Ta) - q_pack) / C_air
        dTf = np.empty(N)
        for i in range(N):
            left = K_in * (Ta - Tf[0]) if i == 0 else Kc * (Tf[i - 1] - Tf[i])
            right = K_out * (T_amb - Tf[-1]) if i == N - 1 else Kc * (Tf[i + 1] - Tf[i])
            dTf[i] = (left + right) / C_f
        return np.concatenate(([dTa], dTf, [q_pack / m_c]))

    y0 = np.concatenate(([T_box0], np.full(N, T_box0), [C_ICE * T_pack0]))
    t_eval = np.arange(0, t_end_h * 3600 + 1, dt_s)
    s = solve_ivp(rhs, [0, t_eval[-1]], y0, t_eval=t_eval, method="BDF", rtol=1e-6, atol=1e-6)
    return dict(t_h=s.t / 3600, T_air=s.y[0], T_pack=pack_T(s.y[-1]),
                UA=k * A_m / box.t_ins, m_c=m_c)

def cold_life_h(t_h, T_air, limit=10.0):
    """WHO PQS: waktu dari penutupan tutup hingga titik terpanas pertama kali mencapai +limit setelah mendingin di bawahnya."""
    below = np.where(T_air < limit)[0]
    if below.size == 0:
        return np.nan
    i0 = below[0]
    up = np.where(T_air[i0:] >= limit)[0]
    return t_h[i0 + up[0]] if up.size else np.nan
