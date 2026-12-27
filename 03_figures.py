import json, numpy as np, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
V = json.load(open("results/validation_who.json")); M = json.load(open("results/main_mc.json"))
MP = json.load(open("results/maps.json")); VS = json.load(open("results/verification_sensitivity.json"))
boxes = ["E004-025", "E004-069", "E004-023"]

# Gambar 1: validasi
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
x = np.arange(3); w = 0.27
obs = [V["tier1"][b]["obs"] for b in boxes]
ax[0].bar(x - w, obs, w, label="Observed (datasheet)", color="k")
ax[0].bar(x, [V["tier1"][b]["zero_fit"] for b in boxes], w, label="Model, zero-fit", color="tab:orange")
ax[0].bar(x + w, [V["tier2"][b]["pred"] for b in boxes], w, label="Model, 1 factor from E004-025", color="tab:blue")
ax[0].set_title("Cold life (+43 C)")
for j, (k, t) in enumerate([("tier3_cool", "Cool life (+43 C)"), ("tier3_warm", "Warm life (-20 C)")], start=1):
    ax[j].bar(x - w, [V[k][b]["obs"] for b in boxes], w, color="k")
    ax[j].bar(x, [V[k][b]["f1"] for b in boxes], w, color="tab:orange")
    ax[j].bar(x + w, [V[k][b]["f25"] for b in boxes], w, color="tab:blue"); ax[j].set_title(t)
for a in ax: a.set_xticks(x); a.set_xticklabels(boxes, fontsize=8); a.set_ylabel("hours")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=8); fig.suptitle("Validation against WHO PQS datasheets (hold-out tests were not used for calibration)", fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("results/figures/fig1_validation.png", dpi=160); plt.close(fig)

# Gambar 2: lintasan contoh
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, strat, ttl in [(ax[0], "frozen", "Frozen gel packs (-18 C), 10 packs"), (ax[1], "conditioned", "Conditioned packs (0 C), 10 packs")]:
    d = np.load(f"results/traj_{strat}_n10.npz"); t = d["t_h"]
    for i in range(40):
        m = t <= d["trip_h"][i]; a.plot(t[m], d["Ta"][m, i], lw=0.7, alpha=0.6)
    a.axhspan(2, 8, color="green", alpha=0.12); a.axhline(2, c="g", lw=0.8); a.axhline(8, c="g", lw=0.8)
    a.set_title(ttl); a.set_xlabel("time since loading (h)"); a.set_xlim(0, 21); a.set_ylim(-8, 25)
ax[0].set_ylabel("compartment-payload temperature (C)")
fig.suptitle("40 Monte Carlo trajectories per strategy (green band = 2-8 C); each stops at its own trip end", fontsize=10)
fig.tight_layout(); fig.savefig("results/figures/fig2_trajectories.png", dpi=160); plt.close(fig)

# Gambar 3: P terhadap n
rows = M["rows"]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, strat in zip(ax, ("frozen", "conditioned")):
    R = [r for r in rows if r["strategy"] == strat]; n = [r["n_packs"] for r in R]
    for key, c, lab in [("P_hot", "tab:red", "P(T > 8 C)"), ("P_cold", "tab:blue", "P(T < 2 C)"), ("P_fail", "k", "P(either)")]:
        a.plot(n, [r[key] for r in R], "o-", c=c, label=lab, ms=3)
    a.plot(n, [r["P_mkt_out"] for r in R], "s--", c="tab:purple", label="P(MKT outside 2-8 C)", ms=3)
    a.axhline(0.05, c="gray", ls=":"); a.set_title(strat.capitalize() + " packs"); a.set_xlabel("number of 0.3 kg gel packs")
ax[0].set_ylabel("probability over trip"); ax[0].legend(fontsize=7)
fig.suptitle("Risk of leaving 2-8 C vs number of packs (N = 4000 per point; 95% CI half-width < 0.02)", fontsize=10)
fig.tight_layout(); fig.savefig("results/figures/fig3_risk_vs_packs.png", dpi=160); plt.close(fig)

# Gambar 4: peta panas
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, key, ylab, ylist in [(ax[0], "map_Tmean", "mean cargo temperature (C)", MP["map_Tmean"]["Tmean"]), (ax[1], "map_delay", "delay beyond 9 h (h)", MP["map_delay"]["delay_h"])]:
    Z = np.array(MP[key]["P_fail"]); im = a.imshow(Z, origin="lower", cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    a.set_xticks(range(len(MP[key]["n"]))); a.set_xticklabels(MP[key]["n"]); a.set_yticks(range(len(ylist))); a.set_yticklabels(ylist)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]): a.text(j, i, f"{Z[i,j]:.2f}", ha="center", va="center", fontsize=8)
    a.set_xlabel("number of packs (conditioned)"); a.set_ylabel(ylab); a.grid(False)
fig.colorbar(im, ax=ax, label="P(leave 2-8 C)", shrink=0.9); fig.suptitle("Decision maps (other inputs sampled; N = 1500 per cell)", fontsize=10)
fig.savefig("results/figures/fig4_decision_maps.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# Gambar 5: nilai mengetahui g
fig, ax = plt.subplots(figsize=(6, 3.8))
base = [r for r in rows if r["strategy"] == "conditioned"]
ax.plot([r["n_packs"] for r in base], [r["P_fail"] for r in base], "k-o", ms=3, label="g unknown, U(0.2, 0.8) W/K")
for g, c in zip(MP["cond_g"]["g"], ("tab:green", "tab:orange", "tab:red")):
    ax.plot(MP["cond_g"]["n"], MP["cond_g"]["P_fail"][MP["cond_g"]["g"].index(g)], "o--", c=c, ms=3, label=f"g = {g} W/K per pack")
ax.axhline(0.05, c="gray", ls=":"); ax.set_xlabel("number of packs"); ax.set_ylabel("P(leave 2-8 C)"); ax.legend(fontsize=7)
ax.set_title("Pack-to-compartment coupling g dominates the answer (conditioned packs)", fontsize=9)
fig.tight_layout(); fig.savefig("results/figures/fig5_value_of_g.png", dpi=160); plt.close(fig)

# Gambar 6: sensitivitas
S = VS["sensitivity"]["conditioned"]; names = list(S)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, key, ttl in [(ax[0], "S1_Tmax", "Peak temperature (overheating)"), (ax[1], "S1_Tmin", "Minimum temperature (overcooling)")]:
    v = np.array([S[n][key] for n in names]); o = np.argsort(v)
    a.barh(np.array(names)[o], v[o], color="tab:blue"); a.set_xlabel("binned first-order variance indicator"); a.set_title(ttl)
fig.suptitle("Binned first-order variance indicators (given-data estimate; 10 conditioned packs, N = 4000)", fontsize=10)
fig.tight_layout(); fig.savefig("results/figures/fig6_sensitivity.png", dpi=160); plt.close(fig)

with open("results/main_mc.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["strategy", "n_packs", "P_hot", "P_cold", "P_fail", "P_fail_lo", "P_fail_hi", "P_mkt_out", "Tmax_med", "Tmax_p95", "Tmin_med", "Tmin_p05", "MKT_med", "MKT_p95"])
    for r in rows: w.writerow([r["strategy"], r["n_packs"], f'{r["P_hot"]:.4f}', f'{r["P_cold"]:.4f}', f'{r["P_fail"]:.4f}', f'{r["P_fail_ci"][0]:.4f}', f'{r["P_fail_ci"][1]:.4f}', f'{r["P_mkt_out"]:.4f}', f'{r["Tmax_med"]:.2f}', f'{r["Tmax_p95"]:.2f}', f'{r["Tmin_med"]:.2f}', f'{r["Tmin_p05"]:.2f}', f'{r["MKT_med"]:.2f}', f'{r["MKT_p95"]:.2f}'])
print("figures done")
