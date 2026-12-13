"""Structural and dynamical analyses: connectome harmonics, controllability, non-normality, Koopman/DMD, PAC, dynamic FC."""
import json, sys
import numpy as np
import scipy.linalg as sl
import scipy.signal as ss
from .data import NETS
from .model import Net, FE, FI
from .tasks import TL, make_trials, stream_drive, run_trials, policy
from .experiments import BASE, POLICIES, brain, ctrl

iu = np.triu_indices(100, 1)


def netmean(b, x):
    return {n: float(x[b.net == i].mean()) for i, n in enumerate(NETS)}


# ---------- connectome harmonics ----------
def harmonics(b):
    d = b.W.sum(1)
    L = np.eye(b.N) - b.W / np.sqrt(np.outer(d, d))
    lam, V = np.linalg.eigh(L)
    return lam, V


def harmonic_report(b):
    lam, V = harmonics(b)
    out = dict(eigenvalues=lam.tolist())
    # how many harmonics are needed to describe each functional network (indicator vector power)
    out["net_power_first10"] = {}
    for i, n in enumerate(NETS):
        x = (b.net == i).astype(float); x -= x.mean(); c = (V.T @ x) ** 2
        out["net_power_first10"][n] = float(c[:10].sum() / c.sum())
    F = b.FC - np.diag(np.diag(b.FC))
    e = np.array([V[:, k] @ F @ V[:, k] for k in range(b.N)])
    out["fc_energy"] = e.tolist()
    out["fc_energy_first10_frac"] = float(np.abs(e[1:11]).sum() / np.abs(e[1:]).sum())
    g = b.hier - b.hier.mean()
    out["gradient_power_first10"] = float(((V.T @ g) ** 2)[:10].sum() / (g @ g))
    out["hemi_harmonic"] = int(np.argmax(np.abs(V.T @ (b.hemi - b.hemi.mean()))))
    return out, lam, V


# ---------- controllability (Gu et al. 2015) ----------
def controllability(b):
    A = b.W / (1 + np.linalg.svd(b.W, compute_uv=False)[0])
    lam, V = np.linalg.eigh(A)
    avg = np.diag(np.linalg.inv(np.eye(b.N) - A @ A))
    modal = ((1 - lam ** 2)[None, :] * V ** 2).sum(1)
    return A, avg, modal


def control_energy(A, ctrl_idx, xf, T=1.0, n=200):
    """Minimum energy to steer dx/dt=(A-I)x+Bu from 0 to xf in time T with inputs on ctrl_idx."""
    N = len(A); Ac = A - np.eye(N); Bm = np.zeros((N, len(ctrl_idx))); Bm[ctrl_idx, range(len(ctrl_idx))] = 1
    ts = np.linspace(0, T, n); Wc = np.zeros((N, N)); Ph = sl.expm(Ac * (T / (n - 1))); M = np.eye(N)
    for _ in ts:
        Wc += M @ Bm @ Bm.T @ M.T * (T / n); M = M @ Ph
    return float(xf @ np.linalg.pinv(Wc, rcond=1e-10) @ xf)


def control_report(b, rng):
    A, avg, modal = controllability(b)
    out = dict(avg=netmean(b, avg), modal=netmean(b, modal),
               avg_vs_strength=float(np.corrcoef(avg, b.W.sum(1))[0, 1]),
               modal_vs_hier=float(np.corrcoef(modal, b.hier)[0, 1]), avg_vs_hier=float(np.corrcoef(avg, b.hier)[0, 1]))
    # energy to switch on each network's pattern from each candidate controller network vs size-matched random sets
    en = {}
    for ci, cn in enumerate(NETS):
        idx = np.where(b.net == ci)[0]; row = {}
        for ti, tn in enumerate(NETS):
            if ti == ci:
                continue
            xf = (b.net == ti).astype(float); xf /= np.linalg.norm(xf)
            row[tn] = np.log10(control_energy(A, idx, xf))
        en[cn] = float(np.mean(list(row.values())))
        rnd = []
        for _ in range(10):
            ridx = rng.choice(b.N, len(idx), replace=False)
            rnd.append(np.mean([np.log10(control_energy(A, ridx, (lambda v: v / np.linalg.norm(v))((b.net == ti).astype(float))))
                                for ti in range(7)]))
        en[cn + "_random_matched"] = float(np.mean(rnd))
    out["log10_energy_as_controller"] = en
    return out, avg, modal


# ---------- linearisation, non-normality ----------
def fixed_point(net, k, T=1500.0):
    """Equilibrium of the delay-free deterministic system (S=E at steady state), found by Newton from the time-averaged state.
    The equilibrium is generally Hopf-unstable (each region is a gamma limit-cycle oscillator); we linearise around it."""
    from scipy.optimize import fsolve
    p, b = net.p, net.b; N = b.N; W, Wp = net.Weff()
    r = net.run(T, 1, [(0.0, k)], seed=0, noise=False, init=net.init, rec="full", windows=[(T - 400, T)])
    E0 = r["wE"][0][0]; osc = float(r["E"][-100:, 0].std(0).max())

    def F(z):
        E, I = z[:N], z[N:]
        xE = net.wEE * E + net.wS * p["s0"] * np.tanh((E - net.Sref) / p["s0"]) - net.wEI * I + W @ E + net.Pv + k["P"]
        xI = p["wIE"] * E - p["wII"] * I + p["Q"] + k["Q"] + p["cffi"] * (Wp @ E)
        return np.r_[-E + FE(xE, p), -I + FI(xI, p)]
    def slavedI(E):                      # I solving I = FI(c - wII I): monotone, bisection
        c = p["wIE"] * E + p["Q"] + k["Q"] + p["cffi"] * (Wp @ E); lo = np.zeros(N); hi = np.ones(N)
        for _ in range(50):
            m = (lo + hi) / 2; up = m - FI(c - p["wII"] * m, p) < 0
            lo = np.where(up, m, lo); hi = np.where(up, hi, m)
        return (lo + hi) / 2
    E = E0.copy()
    for _ in range(20000):               # relax E with inhibition slaved (removes the E-I Hopf instability)
        z = np.r_[E, slavedI(E)]; dE = F(z)[:N]; E = E + 0.02 * dE
        if np.abs(dE).max() < 1e-10:
            break
    z2, info, ier, _ = fsolve(F, z, full_output=True, xtol=1e-12)
    z = z2 if np.abs(F(z2)).max() < np.abs(F(z)).max() else z
    assert np.abs(F(z)).max() < 1e-6, np.abs(F(z)).max()
    return z[:N], z[N:], z[:N].copy(), osc


def jacobian(net, k, fp):
    """Delay-free Jacobian of (E, I, S) around fp under knob setting k."""
    p, b = net.p, net.b; N = b.N; E, I, S, _ = fp
    W, Wp = net.Weff()
    xE = net.wEE * E + net.wS * p["s0"] * np.tanh((S - net.Sref) / p["s0"]) - net.wEI * I + W @ E + net.Pv + k["P"]
    xI = p["wIE"] * E - p["wII"] * I + p["Q"] + k["Q"] + p["cffi"] * (Wp @ E)
    fe = FE(xE, p); gE = p["aE"] * fe * (1 - fe); fi = FI(xI, p); gI = p["aI"] * fi * (1 - fi)
    aE = k["f"] / p["tauE"]; aI = k["f"] / p["tauI"]; Id = np.eye(N)
    J = np.zeros((3 * N, 3 * N))
    J[:N, :N] = aE[:, None] * (-Id + gE[:, None] * (np.diag(net.wEE) + W))
    J[:N, N:2 * N] = np.diag(-aE * gE * net.wEI)
    J[:N, 2 * N:] = np.diag(aE * gE * net.wS / np.cosh((S - net.Sref) / p["s0"]) ** 2)
    J[N:2 * N, :N] = aI[:, None] * gI[:, None] * (p["wIE"] * Id + p["cffi"] * Wp)
    J[N:2 * N, N:2 * N] = np.diag(aI * (-1 - gI * p["wII"]))
    J[2 * N:, :N] = Id / p["tauS"]; J[2 * N:, 2 * N:] = -Id / p["tauS"]
    Bin = np.zeros((3 * N, N)); Bin[:N] = np.diag(aE * gE)
    return J, Bin


def nonnormality(J):
    ev = np.linalg.eigvals(J)
    fro = np.linalg.norm(J)
    out = dict(spectral_abscissa=float(ev.real.max()),
               numerical_abscissa=float(np.linalg.eigvalsh((J + J.T) / 2).max()),
               henrici=float(np.sqrt(max(fro ** 2 - (np.abs(ev) ** 2).sum(), 0)) / fro))
    ts = np.linspace(0.5, 25, 50)   # within one gamma cycle
    g = [np.linalg.norm(sl.expm(J * t), 2) for t in ts]
    lam = ev.real.max(); gn = np.array(g) * np.exp(-lam * ts)   # growth beyond the leading eigenvalue
    out["excess_transient_gain"] = float(gn.max()); out["t_max_gain_ms"] = float(ts[int(np.argmax(gn))])
    out["n_unstable"] = int((ev.real > 0).sum()); out["f_unstable_hz"] = float(np.abs(ev.imag[np.argmax(ev.real)]) / (2 * np.pi) * 1000)
    return out, ev


def linear_report(b, net):
    """Non-normality and module-to-module transfer for the knob states used by the policies (theta switched off)."""
    ctx = np.array([0]); out = {}
    states = {"rest": net.knobs()}
    seg = lambda pol, i: {a: v[0] for a, v in policy(net, pol, ctx, **ctrl())[i][1].items()}
    states["isolation"] = seg("persistent_isolation", 0)
    states["persistent_selective"] = seg("persistent_selective", 0)
    for i, nm in enumerate(["transient_encode", "transient_delay", "transient_response"]):
        states[nm] = seg("transient_selective", i)
    evs = {}
    for nm, k in states.items():
        k = dict(k, thA=np.zeros(b.N))
        fp = fixed_point(net, k)
        J, Bin = jacobian(net, k, fp)
        o, ev = nonnormality(J); evs[nm] = ev
        o["fp_residual_osc"] = fp[3]; o["fp_meanE"] = float(fp[0].mean())
        if o["spectral_abscissa"] < 0:
            H = -np.linalg.solve(J, Bin)[:b.N]            # DC gain E-input -> E
            w = 2 * np.pi * 40 / 1000.0
            Hg = np.abs(np.linalg.solve(1j * w * np.eye(len(J)) - J, Bin)[:b.N])  # 40 Hz gain
            for tag, M in [("dc", H), ("g40", Hg)]:
                gain = lambda src, dst: float(np.abs(M[np.ix_(dst, src)]).sum(1).mean())
                vc, vu = b.idx("Vis", 0), b.idx("Vis", 1)
                o[f"{tag}_viscued_to_cont"] = gain(vc, b.idx("Cont")); o[f"{tag}_visuncued_to_cont"] = gain(vu, b.idx("Cont"))
                o[f"{tag}_viscued_to_motor"] = gain(vc, b.idx("SomMot")); o[f"{tag}_visuncued_to_motor"] = gain(vu, b.idx("SomMot"))
                o[f"{tag}_cont_to_motor"] = gain(b.idx("Cont"), b.idx("SomMot"))
                o[f"{tag}_default_to_motor"] = gain(b.idx("Default"), b.idx("SomMot"))
        out[nm] = o
    # non-normality of the structural operator itself and versus coupling
    out["G_scan"] = {}
    for G in [0.5, 1.5, 3.0, 5.0, 8.0]:
        n2 = Net(b, **dict(BASE, G=G)).calibrate(); k = n2.knobs(); fp = fixed_point(n2, k)
        o, _ = nonnormality(jacobian(n2, k, fp)[0]); o["fp_residual_osc"] = fp[3]; out["G_scan"][str(G)] = o
    return out, evs


# ---------- Koopman / DMD ----------
def hankel_dmd(X, r=20, delays=4, step=5, dt=2.0):
    """X: list of (T, N) trajectories. PCA to r dims, delay embedding, exact DMD. Returns eigenvalues, freq (Hz), tau (ms), modes (N, k)."""
    Xc = np.concatenate(X); mu = Xc.mean(0)
    U, s, Vt = np.linalg.svd(Xc - mu, full_matrices=False); P = Vt[:r].T
    A0, A1 = [], []
    for x in X:
        z = (x[::step] - mu) @ P
        H = np.concatenate([z[i:len(z) - delays + i] for i in range(delays)], 1)
        A0.append(H[:-1]); A1.append(H[1:])
    A0 = np.concatenate(A0); A1 = np.concatenate(A1)
    K = np.linalg.lstsq(A0, A1, rcond=1e-6)[0].T
    lam, Wv = np.linalg.eig(K)
    h = dt * step
    freq = np.angle(lam) / (2 * np.pi * h) * 1000; tau = -h / np.log(np.abs(lam) + 1e-12)
    modes = P @ Wv[-r:]                       # most recent delay block, back in region space
    pred = A0 @ K.T
    r2 = 1 - ((A1 - pred) ** 2).sum() / ((A1 - A1.mean(0)) ** 2).sum()
    return dict(lam=lam, freq=freq, tau=tau, modes=modes, r2=float(r2), K=K)


def dmd_summary(b, d, V):
    o = dict(r2=d["r2"])
    keep = d["freq"] >= 0
    order = np.argsort(-d["tau"] * keep)[:8]
    o["slowest"] = [dict(freq=float(d["freq"][i]), tau_ms=float(d["tau"][i]),
                         top_net=NETS[int(np.argmax([np.abs(d["modes"][b.net == j, i]).mean() for j in range(7)]))],
                         harm_low10=float((np.abs(V[:, :10].T @ d["modes"][:, i]) ** 2).sum() / (np.abs(V.T @ d["modes"][:, i]) ** 2).sum()))
                    for i in order]
    for nm, lo, hi in [("slow<2Hz", -1, 2), ("theta4-8", 4, 8), ("gamma30-60", 30, 60)]:
        m = (d["freq"] >= lo) & (d["freq"] < hi)
        o[f"n_{nm}"] = int(m.sum()); o[f"maxtau_{nm}"] = float(d["tau"][m].max()) if m.any() else 0.0
    return o


# ---------- PAC ----------
def band(x, lo, hi, fs=500.0, axis=0):
    sos = ss.butter(3, [lo, hi], btype="band", fs=fs, output="sos")
    return ss.sosfiltfilt(sos, x, axis=axis)


def tort_mi(phase, amp, nb=18):
    bins = np.clip(((phase + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    m = np.array([amp[bins == i].mean() if (bins == i).any() else 0 for i in range(nb)])
    pdist = m / m.sum()
    mi = (np.log(nb) + (pdist * np.log(pdist + 1e-12)).sum()) / np.log(nb)
    pref = np.angle((pdist * np.exp(1j * (np.arange(nb) + 0.5) / nb * 2 * np.pi - 1j * np.pi)).sum())
    return float(mi), float(pref)


def pac_region(E, phase=None, g=(30, 60)):
    """E: (T, B, N) at 500 Hz. Theta phase from the region itself (or given reference); gamma amplitude envelope."""
    N = E.shape[2]; x = E.astype(np.float64)
    ga = np.abs(ss.hilbert(band(x, *g), axis=0))
    ph = np.angle(ss.hilbert(band(x, 4, 8), axis=0)) if phase is None else phase
    c = slice(100, -100)
    return np.array([tort_mi((ph[c, :, i] if phase is None else ph[c]).ravel(), ga[c, :, i].ravel()) for i in range(N)])


# ---------- dynamic FC ----------
def sliding_fc(x, win, step):
    """x: (T, N) -> (nw, N, N)"""
    return np.array([np.corrcoef(x[s:s + win].T) for s in range(0, len(x) - win + 1, step)])


def rest_report(b, G_list=(0.5, 1.5, 3.0, 5.0, 8.0), T=30000.0, B=4):
    out = {}; keep = None
    for G in G_list:
        net = Net(b, **dict(BASE, G=G)).calibrate()
        r = net.run(T, B, seed=7, init=net.init)
        E = r["E"][500:].astype(np.float64)                      # (T, B, N) @ 500 Hz
        env = np.abs(ss.hilbert(band(E, 30, 60), axis=0))        # gamma envelope (BOLD-like slow proxy)
        sos = ss.butter(3, 2.0, fs=500.0, output="sos"); slow = ss.sosfiltfilt(sos, env, axis=0)[::25]  # 20 Hz
        fcs = [np.corrcoef(slow[:, i].T) for i in range(B)]
        fc = np.mean(fcs, 0)
        o = dict(fc_fit_empirical=float(np.corrcoef(fc[iu], b.FC[iu])[0, 1]), fc_fit_sc=float(np.corrcoef(fc[iu], b.SC[iu])[0, 1]),
                 mean_fc=float(fc[iu].mean()), meanE=float(E.mean()))
        same = b.net[:, None] == b.net[None]
        o["fc_within_minus_between"] = float(fc[same & ~np.eye(b.N, dtype=bool)].mean() - fc[~same].mean())
        d = sliding_fc(slow[:, 0], 60, 10)                       # 3 s windows, 0.5 s step
        v = d[:, iu[0], iu[1]]; fcd = np.corrcoef(v)
        o["fcd_mean"] = float(fcd[np.triu_indices(len(fcd), 6)].mean()); o["fcd_std"] = float(fcd[np.triu_indices(len(fcd), 6)].std())
        ph = np.angle(ss.hilbert(band(E[:, 0], 30, 60), axis=0)); R = np.abs(np.exp(1j * ph).mean(1))
        o["gamma_sync_mean"] = float(R.mean()); o["metastability"] = float(R.std())
        out[str(G)] = o
        if G == BASE["G"]:
            keep = dict(E=E[:, :2], fc=fc, fcd=fcd)
    return out, keep


def task_dynamics(b, V, B=96, seed=11):
    """Record full task trials per policy: time-resolved inter-module coupling, PAC, harmonic energy, Koopman spectra per phase."""
    net = Net(b, **BASE).calibrate(); drive = stream_drive(b, 1.5); rng = np.random.default_rng(seed)
    tr = make_trials(B, rng, ctx=0, dist=True)
    ts = TL["pre"]; td = ts + TL["sample"]; tre = td + TL["delay"]
    out = {}; curves = {}
    vc, vu, cont, mot, dmn = b.idx("Vis", 0), b.idx("Vis", 1), b.idx("Cont"), b.idx("SomMot"), b.idx("Default")
    pairs = {"VisCued-Cont": (vc, cont), "VisUncued-Cont": (vu, cont), "Cont-Motor": (cont, mot), "Cont-Default": (cont, dmn), "VisCued-Motor": (vc, mot)}
    tt = np.arange(0, 1600, 2.0); ref = np.angle(np.exp(1j * 2 * np.pi * 6.0 * tt / 1000))[:, None] * np.ones((1, B))
    for pol in POLICIES:
        r = run_trials(net, tr, pol, drive, seed=seed, rec="full", **ctrl())
        E = r["E"].astype(np.float64)                             # (800, B, N)
        o = {}
        # gamma-envelope coupling in sliding 200 ms windows (within trial), averaged over trials and region pairs
        g = band(E, 30, 60)
        win, step = 100, 25; starts = list(range(0, E.shape[0] - win + 1, step)); cur = {k: [] for k in pairs}
        for s in starts:
            x = g[s:s + win]; x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            for k, (i, j) in pairs.items():
                c = np.einsum("tbi,tbj->bij", x[:, :, i], x[:, :, j]) / win
                cur[k].append(float(np.abs(c).mean()))
        curves[pol] = dict(t=[(s + win / 2) * 2 for s in starts], **cur)
        ph_idx = lambda a, c: (np.array(curves[pol]["t"]) >= a) & (np.array(curves[pol]["t"]) < c)
        for k in pairs:
            c = np.array(cur[k])
            o[f"gcoup_{k}"] = dict(enc=float(c[ph_idx(ts, td + 100)].mean()), delay=float(c[ph_idx(td + 100, tre)].mean()), resp=float(c[ph_idx(tre, tre + 200)].mean()))
        o["coupling_temporal_cv"] = float(np.mean([np.std(cur[k]) / np.mean(cur[k]) for k in pairs]))
        # PAC relative to the 6 Hz control rhythm
        pr = pac_region(E, phase=ref)
        own = pac_region(E)
        o["pac_ref"] = netmean(b, pr[:, 0]); o["pac_own"] = netmean(b, own[:, 0])
        o["pac_ref_viscued"] = float(pr[vc, 0].mean()); o["pac_ref_visuncued"] = float(pr[vu, 0].mean())
        o["pref_phase_viscued"] = float(np.angle(np.exp(1j * pr[vc, 1]).mean())); o["pref_phase_visuncued"] = float(np.angle(np.exp(1j * pr[vu, 1]).mean()))
        o["pref_phase_cont"] = float(np.angle(np.exp(1j * pr[cont, 1]).mean()))
        # harmonic decomposition of the stimulus-evoked pattern per phase (trial-mean minus pre-stimulus baseline)
        base = E[100:200].mean((0, 1))
        for nm, a, c in [("enc", ts, td), ("delay", td + 300, tre), ("resp", tre, tre + 200)]:
            pat = E[int(a / 2):int(c / 2)].mean((0, 1)) - base; co = (V.T @ pat) ** 2
            o[f"harm_low10_{nm}"] = float(co[:10].sum() / co.sum()); o[f"harm_centroid_{nm}"] = float((co * np.arange(b.N)).sum() / co.sum())
        # Koopman spectra per task phase
        for nm, a, c in [("enc", ts, td + 100), ("delay", td + 100, tre), ("resp", tre - 100, tre + 200)]:
            X = [E[int(a / 2):int(c / 2), i] for i in range(B)]
            d = hankel_dmd(X, r=15, delays=3, step=5)
            o[f"koop_{nm}"] = dmd_summary(b, d, V); o[f"koop_{nm}"]["K"] = None
            o.setdefault("_K", {})[nm] = d["K"]
        Ks = o.pop("_K")
        o["koop_operator_change_enc_delay"] = float(np.linalg.norm(Ks["enc"] - Ks["delay"]) / np.linalg.norm(Ks["delay"]))
        o["koop_operator_change_delay_resp"] = float(np.linalg.norm(Ks["resp"] - Ks["delay"]) / np.linalg.norm(Ks["delay"]))
        out[pol] = o
    return out, curves


def main():
    b = brain(); rng = np.random.default_rng(0); res = {}
    res["harmonics"], lam, V = harmonic_report(b)
    res["controllability"], avg, modal = control_report(b, rng)
    net = Net(b, **BASE).calibrate()
    res["linear"], evs = linear_report(b, net)
    print("linear done", flush=True)
    res["rest"], keep = rest_report(b)
    print("rest done", flush=True)
    d = hankel_dmd([keep["E"][:, i] for i in range(2)], r=20, delays=4, step=5)
    res["koopman_rest"] = dmd_summary(b, d, V)
    pr = pac_region(keep["E"]); res["pac_rest_own"] = netmean(b, pr[:, 0])
    res["task"], curves = task_dynamics(b, V)
    json.dump(res, open("results/analysis.json", "w"), indent=1)
    json.dump(curves, open("results/task_coupling_curves.json", "w"))
    np.savez("results/analysis_arrays.npz", lam=lam, V=V, avg=avg, modal=modal, fc_sim=keep["fc"], fcd=keep["fcd"],
             dmd_lam=d["lam"], dmd_freq=d["freq"], dmd_tau=d["tau"], **{"ev_" + k: v for k, v in evs.items()})
    print("done")


if __name__ == "__main__":
    main()
