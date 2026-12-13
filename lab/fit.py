"""Fit the whole-brain model to real resting fMRI (MICs): simulated activity -> Balloon-Windkessel BOLD -> FC and FCD."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, sys, time
import numpy as np
import scipy.signal as ss
from scipy.stats import ks_2samp
from multiprocessing import Pool
from .data import Brain, TR
from .model import Net

BASE = dict(P=1.3, wS0=1.0, wS1=4.5, sigma=0.06, tauE=4.5, tauI=4.5, dt=0.5, G=3.0, cffi=0.7)


def bold(x, dt=0.01):
    """Balloon-Windkessel (Friston 2003 parameters). x: (T, ...) neural activity sampled every dt seconds; returns BOLD at dt."""
    kap, gam, tau, alp, rho, V0 = 0.65, 0.41, 0.98, 0.32, 0.34, 0.02
    k1, k2, k3 = 7 * rho, 2.0, 2 * rho - 0.2
    x = x - x.mean(0)
    s = np.zeros(x.shape[1:]); f = np.ones_like(s); v = np.ones_like(s); q = np.ones_like(s)
    out = np.empty(x.shape, np.float32)
    for t in range(len(x)):
        s = s + dt * (x[t] - kap * s - gam * (f - 1))
        f = np.maximum(f + dt * s, 0.05)
        v = v + dt / tau * (f - v ** (1 / alp))
        q = q + dt / tau * (f * (1 - (1 - rho) ** (1 / f)) / rho - q * v ** (1 / alp - 1))
        out[t] = V0 * (k1 * (1 - q) + k2 * (1 - q / v) + k3 * (1 - v))
    return out


def bp(x, lo=0.01, hi=0.1):
    return ss.sosfiltfilt(ss.butter(2, [lo, hi], btype="band", fs=1 / TR, output="sos"), x, axis=0)


def fcd_vals(x, win=100, step=5):
    """Upper triangle of the FCD matrix (correlation between sliding-window FC patterns; 60 s windows)."""
    iu = np.triu_indices(x.shape[1], 1)
    v = np.array([np.corrcoef(x[s:s + win].T)[iu] for s in range(0, len(x) - win + 1, step)])
    c = np.corrcoef(v)
    return c[np.triu_indices(len(c), win // step)]            # only non-overlapping window pairs


_emp = {}


def empirical(b):
    key = (b.source, b.subject, b.N)
    if key not in _emp:
        ts = [bp(t) for t in b.ts]
        fcs = np.array([np.corrcoef(t.T) for t in ts])
        fcd = np.concatenate([fcd_vals(t) for t in ts])
        _emp[key] = dict(fc=np.tanh(np.arctanh(np.clip(fcs, -.999, .999)).mean(0)), fcd=fcd, fcs=fcs)
    return _emp[key]


def simulate_bold(net, T=300.0, B=2, seed=0, burn=20.0):
    """T seconds of rest -> band-passed BOLD at the scanner TR, (nTR, B, N)."""
    r = net.run((T + burn) * 1000.0, B, seed=seed, init=net.init, rec_dt=2.0)
    E = r["E"]; n = (len(E) // 5) * 5
    x = E[:n].reshape(n // 5, 5, *E.shape[1:]).mean(1)        # 100 Hz
    y = bold(x.astype(np.float64))[int(burn * 100):]
    k = int(round(TR * 100)); y = y[: (len(y) // k) * k].reshape(-1, k, *y.shape[1:]).mean(1)
    sos_g = ss.butter(3, [30, 60], btype="band", fs=500.0, output="sos"); sos_l = ss.butter(3, 2.0, fs=500.0, output="sos")
    env = []
    for i in range(E.shape[1]):                               # gamma-envelope FC at the sub-second scale (no hemodynamics)
        g = np.abs(ss.hilbert(ss.sosfiltfilt(sos_g, E[int(burn * 500):, i].astype(np.float64), axis=0), axis=0))
        env.append(np.corrcoef(ss.sosfiltfilt(sos_l, g, axis=0)[::25].T))
    return bp(y), float(E.mean()), E[int(burn * 500):int(burn * 500) + 5000], np.mean(env, 0)


def score(b, y):
    e = empirical(b); iu = np.triu_indices(b.N, 1); cu = np.triu_indices(100, 1)
    fcs = np.array([np.corrcoef(y[:, i].T) for i in range(y.shape[1])]); fc = fcs.mean(0)
    fcd = np.concatenate([fcd_vals(y[:, i]) for i in range(y.shape[1])])
    sub = np.ix_(~b.ctx, b.ctx)
    return dict(fc_r=float(np.corrcoef(fc[iu], e["fc"][iu])[0, 1]), fc_r_ctx=float(np.corrcoef(fc[:100, :100][cu], e["fc"][:100, :100][cu])[0, 1]),
                fc_r_sctx=float(np.corrcoef(fc[sub].ravel(), e["fc"][sub].ravel())[0, 1]) if b.N > 100 else None,
                fc_mean=float(fc[iu].mean()), fc_mean_emp=float(e["fc"][iu].mean()),
                fcd_ks=float(ks_2samp(fcd, e["fcd"]).statistic), fcd_mean=float(fcd.mean()), fcd_std=float(fcd.std()),
                fcd_mean_emp=float(e["fcd"].mean()), fcd_std_emp=float(e["fcd"].std()),
                sc_fc_r=float(np.corrcoef(b.SC[iu], e["fc"][iu])[0, 1])), fc


def linear_fc(net):
    """Noise-driven linear prediction of slow (BOLD-band) FC around a stable fixed point: zero-frequency cross-spectrum
    of E under independent noise into every E population. Returns (corr matrix, leading Re(eig) in 1/ms) or (None, ev) if unstable."""
    from .analysis import fixed_point, jacobian
    k = net.knobs(); N = net.b.N
    try:
        fp = fixed_point(net, k, T=1500.0)
    except AssertionError:
        return None, np.nan
    J, Bin = jacobian(net, k, fp)
    ev = np.linalg.eigvals(J).real.max()
    if ev >= 0:
        return None, float(ev)
    H = -np.linalg.solve(J, Bin)[:N]
    C = H @ H.T; d = np.sqrt(np.diag(C))
    return C / np.outer(d, d), float(ev)


def spectral_fc(net, freqs=np.arange(20.0, 90.0, 2.0)):
    """Linear-response prediction of BOLD-band FC for the noise-driven (sub-threshold) regime, with the real tract delays:
    cross-spectrum S(w) = H(w) H(w)^+ of E, H(w) = (iw - J(w))^-1 B, coupling W_ij exp(-i w d_ij). For narrow-band Gaussian
    signals the power-envelope correlation equals the squared coherency, so FC_ij ~ |C_ij|^2 / (C_ii C_jj) with C the
    gamma-band complex covariance. Returns (FC prediction, leading Re(eig) of the delay-free Jacobian, peak frequency)."""
    from .analysis import fixed_point, jacobian
    k = net.knobs(); b, p = net.b, net.p; N = b.N
    try:
        fp = fixed_point(net, k, T=1500.0)
    except AssertionError:
        return None, np.nan, np.nan
    J, Bin = jacobian(net, k, fp)
    lam = np.linalg.eigvals(J); ev = float(lam.real.max())
    if ev >= 0:
        return None, ev, np.nan
    W, Wp = net.Weff(); d = net.dsteps * p["dt"]
    JW_E = J[:N, :N] - (J[:N, :N] * (W != 0)) * (1 - np.eye(N))          # strip instantaneous coupling, re-add with delays
    cE = Bin[:N].diagonal()[:, None] * W                                   # aE gE W
    cI = np.where(Wp != 0, J[N:2 * N, :N], 0) * (1 - np.eye(N))
    C = np.zeros((N, N), complex); pw = []
    for fq in freqs:
        w = 2 * np.pi * fq / 1000.0; ph = np.exp(-1j * w * d)
        A = J.astype(complex)
        A[:N, :N] = JW_E + cE * ph
        A[N:2 * N, :N] = J[N:2 * N, :N] - cI + cI * ph
        H = np.linalg.solve(1j * w * np.eye(3 * N) - A, Bin.astype(complex))[:N]
        S = (H @ H.conj().T) / (1 + (w * p["tau_n"]) ** 2)
        C += S; pw.append(np.trace(S).real)
    dg = np.sqrt(C.diagonal().real)
    return np.abs(C / np.outer(dg, dg)) ** 2, ev, float(freqs[int(np.argmax(pw))])


_bc = {}


def get_brain(**kw):
    k = tuple(sorted(kw.items()))
    if k not in _bc:
        _bc[k] = Brain(**kw)
    return _bc[k]


def job(a):
    b = get_brain(**a.get("brain", {}))
    net = Net(b, **dict(BASE, **a.get("net", {}))).calibrate()
    y, mE, E, env = simulate_bold(net, a.get("T", 300.0), a.get("B", 2), a.get("seed", 0))
    o, fc = score(b, y)
    if a.get("others"):                                       # subject specificity: own FC vs every other subject's FC
        g = get_brain(); iu = np.triu_indices(b.N, 1); e = empirical(g)["fcs"]
        o["fc_r_all"] = [float(np.corrcoef(fc[iu], f[iu])[0, 1]) for f in e]
    g = E[:, 0, :100].astype(np.float64); g = g - g.mean(0)
    f, pxx = ss.welch(g, fs=500.0, nperseg=1000, axis=0); pm = pxx.mean(1)
    iu = np.triu_indices(b.N, 1); cu = np.triu_indices(100, 1); e = empirical(b)["fc"]
    o["env_r"] = float(np.corrcoef(env[iu], e[iu])[0, 1]); o["env_r_ctx"] = float(np.corrcoef(env[:100, :100][cu], e[:100, :100][cu])[0, 1])
    o["env_mean"] = float(env[iu].mean())
    if a.get("keep_fc"):
        o["fc"] = fc[iu].round(4).tolist(); o["env"] = env[iu].round(4).tolist()
    return dict(a, meanE=mE, std_fast=float(g.std()), peak_hz=float(f[2:][pm[2:].argmax()]), **o)


def run(jobs, name, nproc=8):
    t = time.time(); res = []
    with Pool(nproc) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs)):
            res.append(o); json.dump(res, open(f"results/fit_{name}.json", "w"))
            print(i + 1, len(jobs), "%.0fs" % (time.time() - t), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k in ("brain", "net", "fc_r", "fc_r_ctx", "fc_r_sctx", "fcd_ks", "fcd_std", "meanE", "fc_mean", "std_fast", "peak_hz", "env_r", "env_r_ctx", "env_mean")}, flush=True)
    return res


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "stage1":      # coupling x which real hierarchy map sets slow recurrence
        jobs = [dict(net=dict(G=G), brain=dict(hier=h)) for h in ["mpc", "nmda", "fc", "none"] for G in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]
        jobs += [dict(net=dict(G=G), brain=dict(source="hcp")) for G in [1.5, 3.0]]
    if w == "rest":        # many simulated "subjects" per coupling value so that FC estimates are not noise-limited
        jobs = [dict(net=dict(G=G), seed=s, B=6, T=300.0, keep_fc=True) for G in [1.5, 3.0, 4.0, 5.0] for s in range(8)]
    if w == "subj":        # individual connectomes: does subject i's model fit subject i's own fMRI better than others'?
        jobs = [dict(net=dict(G=3.0), brain=dict(subject=i), seed=0, B=6, T=300.0, keep_fc=True) for i in range(8)]
    if w == "crit":        # v3: rest at the edge of the quiescent -> gamma transition (drive P just below / at onset)
        jobs = [dict(net=dict(G=4.0, P=P), seed=0, B=6, T=300.0) for P in [0.86, 0.87, 0.88, 0.89, 0.90]]
        jobs += [dict(net=dict(G=4.0, P=P, sigma=0.15), seed=0, B=6, T=300.0) for P in [0.88, 0.90, 0.92]]
    if w == "crit_seeds":
        jobs = [dict(net=dict(G=4.0, P=0.92, sigma=0.15), seed=s, B=6, T=300.0, keep_fc=True) for s in range(1, 9)]
    if w == "subj_crit":
        jobs = [dict(net=dict(G=4.0, P=float(sys.argv[2]), sigma=float(sys.argv[3])), brain=dict(subject=i), seed=0, B=6, T=300.0, others=True) for i in range(8)]
    run(jobs, w)
