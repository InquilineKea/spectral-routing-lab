"""Figures for the perturbation atlas.  python -m lab.atlas_figs"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import perturb as P

o = json.load(open(f"{P.OUT}/atlas.json")); S = o["sites"]; T = [t.replace("motor_", "mot ").replace("memory_", "mem ").replace("leak_", "leak ") for t in o["tasks"]]
BGS = list(o["bg"])

# 1. site x task response matrices (+2 current), p<.05 uncorrected dotted
fig, ax = plt.subplots(1, 3, figsize=(15, 8), sharey=True)
for a, g in zip(ax, BGS):
    m = o["bg"][g]["matrix_amp+2"]; D = np.array(m["delta"]); p = np.array(m["p"])
    im = a.imshow(D, cmap="RdBu_r", vmin=-.1, vmax=.1, aspect="auto")
    y, x = np.nonzero(p < .05); a.plot(x, y, "k.", ms=4)
    a.set_xticks(range(len(T))); a.set_xticklabels(T, rotation=90); a.set_yticks(range(len(S))); a.set_yticklabels(S, fontsize=7)
    a.set_title(f"{g} (n={o['bg'][g]['n_seeds']} seeds)\n{int((p < .05).sum())}/{p.size} cells p<.05, {m['n_fdr']} after FDR", fontsize=10)
fig.colorbar(im, ax=ax, shrink=.6, label="change in task score vs paired sham (+2 current, 4 in-trial epochs)")
fig.savefig("figs/atlas_matrices.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 2. timing: site x epoch decoded-value shift
fig, ax = plt.subplots(1, 3, figsize=(13, 7), sharey=True)
for a, g in zip(ax, BGS):
    X = np.array(o["bg"][g]["timing"]["motor_shift"]).mean(-1)
    im = a.imshow(X, cmap="viridis", vmin=0, vmax=.25, aspect="auto"); a.set_title(g, fontsize=10)
    a.set_xticks(range(len(o["epochs"]))); a.set_xticklabels(o["epochs"], rotation=90); a.set_yticks(range(len(S) + 1)); a.set_yticklabels(S + ["diffuse sham"], fontsize=7)
fig.colorbar(im, ax=ax, shrink=.6, label="rms change of decoded motor value at response (target range +-1)")
fig.savefig("figs/atlas_timing.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 3. analytic metrics vs observed
OBS = ["cortical_response", "persistence_800ms", "motor_shift", "memory_shift", "abs_task_change", "d_motor_wm", "d_memory_wm"]
PR = [k for k in o["analytic"][BGS[0]]["site_level"]["cortical_response"] if k != "reliability"]
fig, ax = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
for j, g in enumerate(BGS):
    for i, key in enumerate(["rho", "rho_thal16"]):
        R = np.array([[o["analytic"][g]["site_level"][ob][p][key] for p in PR] for ob in OBS]); a = ax[i, j]
        im = a.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for (y, x), v in np.ndenumerate(R):
            a.text(x, y, "%.1f" % v, ha="center", va="center", fontsize=6)
        a.set_yticks(range(len(OBS))); a.set_yticklabels(OBS, fontsize=8); a.set_xticks(range(len(PR))); a.set_xticklabels(PR if i else [], rotation=90, fontsize=8)
        a.set_title(f"{g}: {'all 28 sites' if key == 'rho' else '16 thalamic nuclei'}", fontsize=10)
fig.colorbar(im, ax=ax, shrink=.6, label="Spearman rho, analytic metric vs observed effect across sites")
fig.savefig("figs/atlas_analytic.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 4. phase and energy
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
if "phase" in o:
    ph = o["phase"]["phases"]
    for g, d in o["phase"]["bg"].items():
        ax[0].plot(ph, d["motor_wm"]["curve_site_mean"], "o-", label=f"{g} motor WM (p={d['motor_wm']['p_pooled']:.2f})")
        ax[0].plot(ph, d["memory_wm"]["curve_site_mean"], "s--", label=f"{g} memory WM (p={d['memory_wm']['p_pooled']:.2f})")
    ax[0].axhline(0, c="k", lw=.5); ax[0].set_xlabel("pulse phase (fraction of theta cycle)"); ax[0].set_ylabel("change vs sham, mean over sites"); ax[0].legend(fontsize=7); ax[0].set_title("theta-locked pulses")
if "energy" in o:
    for e, d in o["energy"]["epochs"].items():
        for gn, q in d["groups"].items():
            am = np.array(q["amps"]); pos = am > 0
            ax[1].loglog(am[pos], np.maximum(np.array(q["cortical_response"])[pos], 1e-5), "o-" if e == "sample" else "s--", label=f"{gn} / {e}")
            ax[2].semilogx(am[pos], np.array(q["motor_shift"])[pos], "o-" if e == "sample" else "s--", label=f"{gn} / {e}")
    ax[1].set_xlabel("current amplitude"); ax[1].set_ylabel("mean cortical response during stimulation"); ax[1].legend(fontsize=6); ax[1].set_title("dose-response (thal_transient)")
    ax[2].set_xlabel("current amplitude"); ax[2].set_ylabel("rms change of decoded motor value"); ax[2].set_title("readout divergence: saturates when stimulated early")
fig.savefig("figs/atlas_phase_energy.png", dpi=130, bbox_inches="tight"); plt.close(fig)
