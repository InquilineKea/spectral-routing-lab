"""Build the perturbation atlas from the sweeps in results/atlas: response matrices, timing / phase / energy summaries and the
comparison with analytic control metrics.  python -m lab.atlas"""
import json, os
import numpy as np
from scipy.stats import spearmanr, rankdata, t as tdist
from . import perturb as P
from .analysis import harmonics

O = P.OUT
TASKS = ["motor_wm", "motor_dist", "motor_leak_uncued", "motor_leak_distr", "motor_gen_ctx",
         "memory_wm", "memory_dist", "memory_leak_uncued", "memory_leak_distr", "memory_gen_ctx"]
INTRIAL = ["sample", "early_delay", "distractor", "late_delay"]


def grid(stage, names, tag=""):
    """-> meta, D[bg][seed, site, *names, key] = perturbed - paired sham, Y0[bg][seed, key], dE dicts."""
    m, z = P.load(stage + tag); c = m["conds"]
    S = list(dict.fromkeys(x["site"] for x in c)); ax = [list(dict.fromkeys(x[n] for x in c)) for n in names]
    sh = (len(m["bgs"]), len(m["seeds"]), len(S)) + tuple(len(a) for a in ax)
    assert np.prod(sh[2:]) == len(c)
    D = (z["Y"] - z["Y0"][:, :, None]).reshape(sh + (len(m["keys"]),))
    return m, S, ax, D, z["Y0"], z["dE_resp"].reshape(sh + (-1,)), z["dE_stim"].reshape(sh + (-1,))


def tstat(A):
    """A[seed, ...] -> mean, sem, two-sided p (paired t over seeds)."""
    n = len(A); mu = A.mean(0); se = A.std(0, ddof=1) / np.sqrt(n) + 1e-12
    return mu, se, 2 * tdist.sf(np.abs(mu / se), n - 1)


def bh(p, q=0.05):
    """Benjamini-Hochberg: boolean mask of discoveries."""
    f = np.sort(p.ravel()); k = np.nonzero(f <= q * np.arange(1, len(f) + 1) / len(f))[0]
    return p <= (f[k.max()] if len(k) else -1)


def perm_rho(x, y, n=5000, rng=np.random.default_rng(0)):
    r = spearmanr(x, y)[0]; rx, ry = rankdata(x), rankdata(y)
    nul = np.array([np.corrcoef(rng.permutation(rx), ry)[0, 1] for _ in range(n)])
    return float(r), float((np.abs(nul) >= abs(r)).mean())


def reliab(A):
    """Split-seed reliability of a per-site profile A[seed, site] (Spearman-Brown corrected)."""
    h = len(A) // 2; r = np.corrcoef(A[:h].mean(0), A[h:2 * h].mean(0))[0, 1] if h else np.corrcoef(A[0], A[1])[0, 1]
    if len(A) == 3:
        r = np.mean([np.corrcoef(A[i], A[j])[0, 1] for i, j in [(0, 1), (0, 2), (1, 2)]]); return float(3 * r / (1 + 2 * r))
    return float(2 * r / (1 + r))


def main():
    b = P.brain(); out = {}; N = b.N; cx = np.arange(100); sub = np.arange(100, N)
    m, S, (EP, AMP), D, Y0, dR, dS = grid("site_epoch", ["epoch", "amp"]); K = m["keys"]; ki = K.index
    data = {g: dict(D=D[i], Y0=Y0[i], dR=dR[i], dS=dS[i]) for i, g in enumerate(m["bgs"])}
    if os.path.exists(f"{O}/site_epoch_b.npz"):
        mb, _, _, Db, Y0b, dRb, dSb = grid("site_epoch", ["epoch", "amp"], "_b")
        for i, g in enumerate(mb["bgs"]):
            for k, v in dict(D=Db[i], Y0=Y0b[i], dR=dRb[i], dS=dSb[i]).items():
                data[g][k] = np.concatenate([data[g][k], v])
    ns = S.index("diffuse"); sites = S[:ns]; ie = [EP.index(e) for e in INTRIAL]
    out["sites"] = sites; out["epochs"] = EP; out["amps"] = AMP; out["tasks"] = TASKS; out["bg"] = {}
    tk = [ki(t) for t in TASKS]
    for g, d in data.items():
        A = d["D"]; o = dict(n_seeds=len(A), sham={t: [float(d["Y0"][:, ki(t)].mean()), float(d["Y0"][:, ki(t)].std(ddof=1))] for t in TASKS})
        # --- nucleus-by-task response matrices: in-trial epochs averaged, one matrix per polarity; site minus diffuse sham
        M = A[:, :, ie].mean(2)[..., tk]                               # seed, site(+diffuse), pol, task
        for pi, a in enumerate(AMP):
            mu, se, p = tstat(M[:, :ns, pi]); mud, sed, pd = tstat(M[:, :ns, pi] - M[:, ns:, pi])
            o[f"matrix_amp{a:+g}"] = dict(delta=mu.tolist(), sem=se.tolist(), p=p.tolist(), fdr=bh(p).tolist(),
                                          delta_vs_diffuse=mud.tolist(), p_vs_diffuse=pd.tolist(), fdr_vs_diffuse=bh(pd).tolist(),
                                          diffuse=M[:, ns, pi].mean(0).tolist(), diffuse_sem=(M[:, ns, pi].std(0, ddof=1) / np.sqrt(len(M))).tolist(),
                                          frac_p05=float((p < .05).mean()), n_fdr=int(bh(p).sum()), n_fdr_vs_diffuse=int(bh(pd).sum()))
            np.savetxt(f"{O}/matrix_{g}_amp{a:+g}.csv", np.c_[mu, se], delimiter=",", fmt="%.4f", comments="",
                       header="row order: " + " ".join(sites) + " | cols: delta then sem for " + " ".join(TASKS))
        # --- full site x epoch x polarity x task tensor
        mu, se, p = tstat(A[..., tk]); o["full"] = dict(frac_p05=float((p[:ns] < .05).mean()), n_fdr=int(bh(p[:ns]).sum()), n_cells=int(p[:ns].size))
        np.savez_compressed(f"{O}/tensor_{g}.npz", delta=mu.astype(np.float32), sem=se.astype(np.float32), p=p.astype(np.float32))
        # --- site-general effect (all sites pooled) per epoch and polarity
        G = A[:, :ns][..., tk].mean(1); mu, se, p = tstat(G)
        o["general"] = dict(delta=mu.tolist(), sem=se.tolist(), p=p.tolist())
        # --- timing: site x epoch for the decoded-value shift (rms change of the frozen readout's output) and WM
        o["timing"] = {k: A[..., ki(k)].mean(0).tolist() for k in ["motor_shift", "memory_shift", "motor_wm", "memory_wm"]}
        o["reliability"] = {k: reliab(A[:, :ns, ie][..., ki(k)].mean((2, 3))) for k in ["motor_shift", "memory_shift", "motor_wm", "memory_wm", "motor_leak_uncued", "motor_leak_distr"]}
        o["median_sem"] = float(np.median(tstat(M[:, :ns])[1])); o["min_detectable"] = float(o["median_sem"] * tdist.ppf(.975, len(A) - 1))
        out["bg"][g] = o
    # ---------------- analytic metrics vs observed ----------------
    met = json.load(open(f"{O}/metrics.json")); step = np.load(f"{O}/linear_step.npz"); assert met["sites"] == sites
    lam, V = harmonics(b); Hs = V[:, :11] @ V[:, :11].T; Wsg = b.W * b.sign
    cmpo = {}
    for g, d in data.items():
        A = d["D"][:, :ns]; ip = AMP.index(2.0)
        stim = np.linalg.norm(d["dS"][:, :ns][..., cx], axis=-1)[:, :, ie].mean((2, 3))             # cortical response while stimulating
        pers = np.linalg.norm(d["dR"][:, :ns, EP.index("sample")][..., cx], axis=-1).mean(2)        # still there 800 ms later
        obs = dict(cortical_response=stim, persistence_800ms=pers,
                   motor_shift=A[:, :, ie][..., ki("motor_shift")].mean((2, 3)), memory_shift=A[:, :, ie][..., ki("memory_shift")].mean((2, 3)),
                   d_motor_wm=A[:, :, ie][..., ki("motor_wm")].mean((2, 3)), d_memory_wm=A[:, :, ie][..., ki("memory_wm")].mean((2, 3)),
                   abs_task_change=np.abs(A[:, :, ie][..., tk].mean(0)).mean((1, 2, 3))[None])
        L = met["linear"][g]; pred = dict(met["structural"], **L)
        tab = {}
        for on, ov in obs.items():
            y = ov.mean(0); tab[on] = dict(reliability=reliab(ov) if len(ov) > 1 else None)
            for pn, pv in pred.items():
                r, p = perm_rho(np.array(pv), y); rt = spearmanr(np.array(pv)[12:], y[12:])[0]
                tab[on][pn] = dict(rho=r, p=p, rho_thal16=float(rt))
        # spatial pattern of the cortical response to +2 stimulation of each site vs three predictions
        pat = {}
        Eobs = d["dS"][:, :ns, :, ip].mean(0)[:, ie].mean(1)[:, cx]                                 # site, cortex
        for pn, Pm in dict(structural_W=Wsg[np.ix_(cx, sub)], harmonic_lowpass=Hs[np.ix_(cx, sub)], linearised=step[g][cx]).items():
            rr = [np.corrcoef(Pm[:, i], Eobs[i])[0, 1] if Pm[:, i].std() > 0 else np.nan for i in range(ns)]
            pat[pn] = dict(mean_r=float(np.nanmean(rr)), per_site=[float(x) for x in rr])
        h = len(d["dS"]) // 2
        Ea = d["dS"][:h, :ns, :, ip].mean(0)[:, ie].mean(1)[:, cx]; Eb = d["dS"][h:, :ns, :, ip].mean(0)[:, ie].mean(1)[:, cx]
        pat["split_seed_ceiling"] = float(np.mean([np.corrcoef(Ea[i], Eb[i])[0, 1] for i in range(ns)]))
        # transmission along striatum -| pallidum -| thalamus -> cortex: mean |dE| per node group while stimulating (+2, in-trial epochs)
        Ea = np.abs(d["dS"][:, :ns, :, ip].mean(0)[:, ie].mean(1)); grp = dict(striatum=b.net == 8, pallidum=b.net == 9, thalamus=b.net == 7, cortex=np.arange(N) < 100)
        chain = {src: {gn: float(np.mean([np.delete(Ea[i], 100 + i)[np.delete(gm, 100 + i)].mean() for i in range(ns) if sel(sites[i])])) for gn, gm in grp.items()}
                 for src, sel in dict(striatum=lambda s: s[1:] in ("caud", "put", "accumb"), pallidum=lambda s: s[1:] == "pal", thalamus=lambda s: "thal" in s,
                                      hippo_amyg=lambda s: s[1:] in ("hippo", "amyg")).items()}
        cmpo[g] = dict(site_level=tab, pattern=pat, linear_info=met["info"][g], chain=chain)
    out["analytic"] = cmpo
    # ---------------- theta phase ----------------
    if os.path.exists(f"{O}/phase.npz"):
        m2, S2, (PH,), D2, Y02, dR2, _ = grid("phase", ["phase"]); rng = np.random.default_rng(1); ph = {}
        amp1 = lambda X: np.abs((X * np.exp(-2j * np.pi * np.array(PH))).mean(-1)) * 2          # first-harmonic amplitude over phase
        for gi, g in enumerate(m2["bgs"]):
            o = {}
            for k in ["motor_shift", "memory_shift", "motor_wm", "memory_wm", "motor_leak_distr", "memory_leak_distr"]:
                X = D2[gi][:, :ns, :, m2["keys"].index(k)]                                      # seed, site, phase
                a = amp1(X.mean(0)); nul = np.array([amp1(np.stack([np.roll(x, rng.integers(8), -1) for x in X]).mean(0)).mean() for _ in range(2000)])
                nul_site = np.array([amp1(np.stack([np.roll(x, rng.integers(8, size=1)[0], -1) for x in X]).mean(0)) for _ in range(500)])
                o[k] = dict(mean_over_phase=X.mean((0, 2)).tolist(), phase_mod_amp=a.tolist(), mean_amp=float(a.mean()), null_mean_amp=float(nul.mean()),
                            p_pooled=float((nul >= a.mean()).mean()), n_sites_p05=int(((nul_site >= a[None]).mean(0) < .05).sum()),
                            pref_phase=(np.angle((X.mean(0) * np.exp(-2j * np.pi * np.array(PH))).mean(-1)) / (2 * np.pi) % 1).tolist(),
                            curve_site_mean=X.mean((0, 1)).tolist())
            X = np.linalg.norm(dR2[gi][:, :ns][..., cx], axis=-1); a = amp1(X.mean(0))
            o["cortical_persistence"] = dict(phase_mod_amp=a.tolist(), rel_mod=float((a / X.mean((0, 2))).mean()))
            ph[g] = o
        out["phase"] = dict(phases=PH, pulse=m2["pulse"], amp=4.0, bg=ph)
    # ---------------- energy ----------------
    if os.path.exists(f"{O}/energy.npz"):
        m3, S3, (E3, A3), D3, _, _, dS3 = grid("energy", ["epoch", "amp"]); g = m3["bgs"][0]; en = {}
        GR = dict(striatum=[0, 1, 5, 6, 7, 11], pallidum=[2, 8], hippo_amyg=[3, 4, 9, 10], thalamus=list(range(12, 28)), diffuse=[ns])
        base = data[g]["D"][:3]
        for e in E3:
            amps = sorted(A3 + AMP); X = np.zeros((3, len(S), len(amps), len(K)))
            for j, a in enumerate(amps):
                X[:, :, j] = base[:, :, EP.index(e), AMP.index(a)] if a in AMP else D3[0][:, :, E3.index(e), A3.index(a)]
            o = dict(amps=amps, energy=[a * a * 200.0 for a in amps])
            for k in ["motor_shift", "memory_shift", "motor_wm", "memory_wm", "motor_dist", "motor_leak_uncued"]:
                Z = X[..., ki(k)]; mu, se, p = tstat(Z[:, :ns].mean(1))
                o[k] = dict(site_mean=mu.tolist(), sem=se.tolist(), p=p.tolist(), diffuse=Z[:, ns].mean(0).tolist(), by_site=Z[:, :ns].mean(0).tolist())
            sh = X[:, :ns][..., ki("motor_shift")].mean(0); pos = [amps.index(a) for a in (0.5, 1.0, 2.0, 4.0)]
            o["shift_loglog_slope"] = float(np.polyfit(np.log([0.5, 1, 2, 4]), np.log(sh[:, pos].mean(0)), 1)[0])
            o["groups"] = {gn: dict(amps=A3, motor_shift=D3[0][:, ix, E3.index(e)][..., ki("motor_shift")].mean((0, 1)).tolist(),
                                    cortical_response=np.linalg.norm(dS3[0][:, ix, E3.index(e)][..., :100], axis=-1).mean((0, 1)).tolist()) for gn, ix in GR.items()}
            en[e] = o
        out["energy"] = dict(bg=g, epochs=en)
    # ---------------- context switch ----------------
    if os.path.exists(f"{O}/switch.npz"):
        m4, S4, (E4, A4), D4, Y04, _, _ = grid("switch", ["epoch", "amp"]); sw = {}
        for gi, g in enumerate(m4["bgs"]):
            kk = [k for k in m4["keys"] if k.split("_", 1)[1] in ("stay", "switch", "intrusion")]; ix = [m4["keys"].index(k) for k in kk]
            mu, se, p = tstat(D4[gi][:, :ns][..., ix]); G = D4[gi][:, :ns][..., ix].mean(1); gm, gs, gp = tstat(G)
            sw[g] = dict(keys=kk, epochs=E4, amps=A4, sham=Y04[gi][:, ix].mean(0).tolist(), delta=mu.tolist(), sem=se.tolist(), frac_p05=float((p < .05).mean()),
                         n_fdr=int(bh(p).sum()), n_cells=int(p.size), general=gm.tolist(), general_p=gp.tolist(), diffuse=D4[gi][:, ns][..., ix].mean(0).tolist())
        out["switch"] = sw
    json.dump(out, open(f"{O}/atlas.json", "w"))
    return out


if __name__ == "__main__":
    o = main(); np.set_printoptions(precision=3, suppress=True, linewidth=220)
    for g, d in o["bg"].items():
        print("==", g, "seeds", d["n_seeds"], "| full tensor: frac p<.05", round(d["full"]["frac_p05"], 3), "FDR hits", d["full"]["n_fdr"], "/", d["full"]["n_cells"], "| reliability", {k: round(v, 2) for k, v in d["reliability"].items()})
        for a in o["amps"]:
            mm = d[f"matrix_amp{a:+g}"]; print("  amp", a, "frac p<.05", round(mm["frac_p05"], 3), "FDR", mm["n_fdr"], "vs diffuse FDR", mm["n_fdr_vs_diffuse"], "| site-mean", np.array(mm["delta"]).mean(0), "| diffuse", np.array(mm["diffuse"]))
        print("  general motor_wm by epoch x pol", np.array(d["general"]["delta"])[..., 0].round(3).tolist(), "p", np.array(d["general"]["p"])[..., 0].round(3).tolist())
    for g, d in o["analytic"].items():
        print("== analytic", g, d["linear_info"]); print("  chain", {s: {k: round(v, 4) for k, v in c.items()} for s, c in d["chain"].items()}); print("  pattern", {k: (round(v["mean_r"], 3) if isinstance(v, dict) else round(v, 3)) for k, v in d["pattern"].items()})
        for on, t in d["site_level"].items():
            print("  %-18s rel %s " % (on, None if t["reliability"] is None else round(t["reliability"], 2)), " ".join("%s %.2f%s/%.2f" % (pn, v["rho"], "*" if v["p"] < .05 else "", v["rho_thal16"]) for pn, v in t.items() if pn != "reliability"))
    for g, d in o.get("phase", {}).get("bg", {}).items():
        print("== phase", g, {k: (round(v["mean_amp"], 4), round(v["null_mean_amp"], 4), v["p_pooled"], v["n_sites_p05"]) for k, v in d.items() if "mean_amp" in v}, "cortical rel mod", round(d["cortical_persistence"]["rel_mod"], 3))
    for e, d in o.get("energy", {}).get("epochs", {}).items():
        print("== energy", e, d["amps"], "shift", np.array(d["motor_shift"]["site_mean"]), "slope", round(d["shift_loglog_slope"], 2), "\n   d motor_wm", np.array(d["motor_wm"]["site_mean"]), "p", np.array(d["motor_wm"]["p"]), "diffuse", np.array(d["motor_wm"]["diffuse"]))
    for g, d in o.get("switch", {}).items():
        print("== switch", g, d["keys"], "sham", np.round(d["sham"], 3), "frac p<.05", round(d["frac_p05"], 3), "FDR", d["n_fdr"], "/", d["n_cells"], "\n general", np.round(d["general"], 3).tolist(), "\n p", np.round(d["general_p"], 3).tolist())
