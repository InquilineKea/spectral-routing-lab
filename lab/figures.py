import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import Brain, NETS
from .analysis import controllability

b = Brain()
R = json.load(open("results/tasks_all.json")); RR = json.load(open("results/tasks_reset.json"))
A = json.load(open("results/analysis.json")); Z = np.load("results/analysis_arrays.npz"); CU = json.load(open("results/task_coupling_curves.json"))
for r in RR:
    if r["ctrl"]["reset"] == 200.0 and r["ctrl"]["reset_mot"]:
        R.append(dict(r, kind="main"))
POL = ["uncontrolled", "persistent_sync", "persistent_isolation", "persistent_selective", "transient_selective", "transient_reset"]
COL = dict(zip(POL, ["#888888", "#d62728", "#1f77b4", "#ff7f0e", "#2ca02c", "#17becf"]))
ms = lambda rows, k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows], ddof=1) / np.sqrt(len(rows)))

# Fig 1: policies x tasks
M = [("wm", "working memory\n(no distractor)"), ("dist", "target r with\ndistractor"), ("leak_distr", "distractor\nleak (lower=better)"), ("leak_uncued", "uncued-stream\nleak (lower=better)"),
     ("switch", "trial 2 after\ncontext switch"), ("stay", "trial 2,\nsame context"), ("intrusion", "old-item\nintrusion (lower=better)"), ("gen_ctx", "generalize\nacross context"), ("gen_range", "generalize\nto unseen range")]
fig, ax = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
for a, rd in zip(ax, ["motor", "memory"]):
    for i, p in enumerate(POL):
        rows = [r for r in R if r["kind"] == "main" and r["pol"] == p]
        v = [ms(rows, f"{rd}_{k}") for k, _ in M]
        a.bar(np.arange(len(M)) + (i - 2.5) * 0.14, [x[0] for x in v], 0.14, yerr=[x[1] for x in v], color=COL[p], label=p, capsize=1.5)
    a.axhline(0, color="k", lw=0.5); a.set_ylabel(f"decoding r\n({'somatomotor' if rd == 'motor' else 'control+default'} readout)")
ax[0].legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18)); ax[1].set_xticks(range(len(M))); ax[1].set_xticklabels([m[1] for m in M], fontsize=9)
fig.suptitle("Task battery on the HCP Schaefer-100 connectome (mean ± s.e.m. over seeds; G=3, control gain=1)", y=1.0); fig.tight_layout(); fig.savefig("figs/fig1_tasks.png", dpi=130); plt.close()

# Fig 2: regime maps
Gs = [0.5, 1.5, 3.0, 5.0, 8.0]; gs = [0.25, 0.5, 1.0, 1.5, 2.0]; SP = ["persistent_sync", "persistent_isolation", "persistent_selective", "transient_selective"]
def cell(p, G, g, k):
    return np.mean([r[k] for r in R if r["kind"] == "sweep" and r["pol"] == p and r["net"]["G"] == G and r["ctrl"]["gain"] == g])
def maps(p):
    integ = np.array([[max(0, 0.5 * (cell(p, G, g, "memory_resp_tgt") + cell(p, G, g, "motor_resp_tgt"))) for g in gs] for G in Gs])
    leak = np.array([[max(0, cell(p, G, g, "memory_leak_distr"), cell(p, G, g, "motor_leak_uncued"), cell(p, G, g, "memory_leak_uncued")) for g in gs] for G in Gs])
    return integ, leak, integ * (1 - leak)
fig, ax = plt.subplots(3, 4, figsize=(14, 9)); co = {}
for j, p in enumerate(SP):
    mm = maps(p); co[p] = mm
    for i, (m, t, cm, vm) in enumerate(zip(mm, ["integration: target r (memory+motor mean)", "loss of specialization: irrelevant-info leak", "coexistence = integration x (1 - leak)"], ["viridis", "magma", "viridis"], [0.8, 0.7, 0.7])):
        im = ax[i, j].imshow(m, origin="lower", vmin=0, vmax=vm, cmap=cm, aspect="auto")
        for y in range(5):
            for x in range(5):
                ax[i, j].text(x, y, "%.2f" % m[y, x], ha="center", va="center", color="w" if m[y, x] < vm * 0.6 else "k", fontsize=8)
        ax[i, j].set_xticks(range(5)); ax[i, j].set_xticklabels(gs); ax[i, j].set_yticks(range(5)); ax[i, j].set_yticklabels(Gs)
        ax[i, j].set_title(f"{p}\n{t}" if i == 0 else t, fontsize=9)
        if j == 0: ax[i, j].set_ylabel("global coupling G")
        if i == 2: ax[i, j].set_xlabel("control gain")
fig.tight_layout(); fig.savefig("figs/fig2_regimes.png", dpi=130); plt.close()
json.dump({p: dict(integration=m[0].tolist(), leak=m[1].tolist(), coexistence=m[2].tolist(), best=float(m[2].max()), n_cells_above_0p3=int((m[2] > 0.3).sum())) for p, m in co.items()}, open("results/regimes.json", "w"), indent=1)

# Fig 3: time-resolved coupling + ablation + lag
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for a, k in zip(ax[0], ["VisCued-Cont", "VisUncued-Cont", "Cont-Motor"]):
    for p in POL[:5]:
        a.plot(CU[p]["t"], CU[p][k], color=COL[p], label=p)
    for t in [400, 600, 1400]: a.axvline(t, color="k", ls=":", lw=0.7)
    a.axvspan(900, 1100, color="r", alpha=0.08); a.set_title(f"gamma-band coupling {k}\n(sample 400-600, distractor 900-1100, response 1400-1600 ms)", fontsize=9); a.set_xlabel("ms")
ax[0, 0].legend(fontsize=7); ax[0, 0].set_ylabel("mean |r| of 30-60 Hz activity, 200 ms windows")
U = ["f", "th", "Q", "f+th", "f+Q", "th+Q", "f+th+Q"]
for a, rd in zip(ax[1, :2], ["motor", "memory"]):
    for i, p in enumerate(["persistent_selective", "transient_selective"]):
        for jx, (k, h) in enumerate([("wm", ""), ("leak_distr", "//")]):
            v = []
            for u in U:
                rows = [r for r in R if r["pol"] == p and ((r["kind"] == "ablate" and "+".join(r["ctrl"]["use"]) == u) or (u == "f+th+Q" and r["kind"] == "main"))]
                v.append(ms(rows, f"{rd}_{k}"))
            a.bar(np.arange(len(U)) + (2 * i + jx - 1.5) * 0.2, [x[0] for x in v], 0.2, yerr=[x[1] for x in v], color=COL[p], hatch=h, alpha=1 - 0.45 * jx,
                  label=f"{p}: {'WM target r' if jx == 0 else 'distractor leak'}")
    a.set_xticks(range(len(U))); a.set_xticklabels(U); a.set_title(f"knob ablation ({rd} readout): f=frequency, th=theta phase, Q=inhibition", fontsize=9); a.axhline(0, color="k", lw=0.5)
ax[1, 0].legend(fontsize=7)
lg = sorted({r["ctrl"]["lag"] for r in R if r["kind"] == "lag"})
for rd, ls in [("motor", "-"), ("memory", "--")]:
    v = [ms([r for r in R if r["kind"] == "lag" and r["ctrl"]["lag"] == l], f"{rd}_wm") for l in lg]
    ax[1, 2].errorbar(lg, [x[0] for x in v], [x[1] for x in v], ls=ls, color=COL["transient_selective"], label=f"{rd} WM")
    v = [ms([r for r in R if r["kind"] == "lag" and r["ctrl"]["lag"] == l], f"{rd}_leak_distr") for l in lg]
    ax[1, 2].errorbar(lg, [x[0] for x in v], [x[1] for x in v], ls=ls, color="r", label=f"{rd} distractor leak")
ax[1, 2].set_xlabel("route-switch lag (ms)"); ax[1, 2].set_title("transient policy: timing of route switches", fontsize=9); ax[1, 2].legend(fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig3_dynamics.png", dpi=130); plt.close()

# Fig 4: structure and linear analyses
fig, ax = plt.subplots(2, 4, figsize=(17, 8)); V = Z["V"]
for j in range(3):
    ax[0, j].scatter(b.xyz[:, 0], b.xyz[:, 1], c=V[:, j + 1], cmap="RdBu_r", s=45, edgecolors="k", linewidths=0.3); ax[0, j].set_title(f"connectome harmonic {j + 1} (axial view)", fontsize=9); ax[0, j].set_aspect("equal"); ax[0, j].axis("off")
pw = A["harmonics"]["net_power_first10"]; ax[0, 3].bar(NETS, [pw[n] for n in NETS], color="#555"); ax[0, 3].set_title("share of each Yeo network's pattern\nin the 10 lowest harmonics", fontsize=9); ax[0, 3].tick_params(axis="x", rotation=45)
_, avg, modal = controllability(b); z = lambda x: (x - x.mean()) / x.std(); w = 0.4
ax[1, 0].bar(np.arange(7) - w / 2, [z(avg)[b.net == i].mean() for i in range(7)], w, label="average"); ax[1, 0].bar(np.arange(7) + w / 2, [z(modal)[b.net == i].mean() for i in range(7)], w, label="modal")
ax[1, 0].set_xticks(range(7)); ax[1, 0].set_xticklabels(NETS, rotation=45); ax[1, 0].legend(fontsize=8); ax[1, 0].set_title("controllability (z-score) by network", fontsize=9)
en = A["controllability"]["log10_energy_as_controller"]
ax[1, 1].bar(np.arange(7) - w / 2, [en[n] for n in NETS], w, label="network as controller"); ax[1, 1].bar(np.arange(7) + w / 2, [en[n + "_random_matched"] for n in NETS], w, label="size-matched random set")
ax[1, 1].set_xticks(range(7)); ax[1, 1].set_xticklabels(NETS, rotation=45); ax[1, 1].set_ylim(6.5, 8.8); ax[1, 1].legend(fontsize=8); ax[1, 1].set_title("log10 energy to switch on another network's pattern", fontsize=9)
for nm, c in [("rest", "k"), ("transient_encode", "#2ca02c"), ("transient_delay", "#17becf"), ("isolation", "#1f77b4")]:
    ev = Z["ev_" + nm]; ax[1, 2].plot(ev.real, ev.imag / (2 * np.pi) * 1000, ".", ms=3, color=c, label=nm)
ax[1, 2].axvline(0, color="r", lw=0.6); ax[1, 2].set_xlim(-0.6, 0.2); ax[1, 2].set_xlabel("Re(lambda) (1/ms)"); ax[1, 2].set_ylabel("Hz"); ax[1, 2].legend(fontsize=7); ax[1, 2].set_title("Jacobian spectrum per routing state", fontsize=9)
G = sorted(A["rest"], key=float); ax[1, 3].plot([float(g) for g in G], [A["rest"][g]["fc_fit_empirical"] for g in G], "o-", label="simulated vs HCP FC (r)")
ax[1, 3].plot([float(g) for g in G], [A["rest"][g]["metastability"] for g in G], "s--", label="gamma metastability"); ax[1, 3].axhline(0.264, color="gray", ls=":", label="SC vs FC baseline"); ax[1, 3].set_xlabel("global coupling G"); ax[1, 3].legend(fontsize=7); ax[1, 3].set_title("resting-state validation", fontsize=9)
fig.tight_layout(); fig.savefig("figs/fig4_structure.png", dpi=130); plt.close()
print(json.dumps({p: (v["best"], v["n_cells_above_0p3"]) for p, v in json.load(open("results/regimes.json")).items()}))
for l in lg:
    print("lag", l, {k: round(ms([r for r in R if r["kind"] == "lag" and r["ctrl"]["lag"] == l], k)[0], 2) for k in ["motor_wm", "memory_wm", "motor_leak_distr", "memory_leak_distr"]})
print("ctrl z avg", {n: round(float(z(avg)[b.net == i].mean()), 2) for i, n in enumerate(NETS)}); print("ctrl z modal", {n: round(float(z(modal)[b.net == i].mean()), 2) for i, n in enumerate(NETS)})
