"""Context-dependent delayed report with a single fixed linear readout from the somatomotor network.

Two stimulus streams enter left / right visual cortex. A context (L/R) says which stream's sample item
must be reported after a delay; a distractor may hit BOTH streams mid-delay. The readout never sees the
context, so selection has to be done by the control policy (frequency / theta phase / inhibition per module).
"""
import numpy as np
from .data import NETS

TL = dict(pre=400.0, sample=200.0, delay=800.0, resp=200.0, dist_on=300.0, dist_dur=200.0)
DEF_CTRL = dict(thA=0.25, detune=0.7, Q=1.0, lag=50.0, use=("f", "th", "Q"))


def stream_drive(brain, amp=1.0):
    """Unit drive patterns for the two streams: all left / right visual-network parcels."""
    d = np.zeros((2, brain.N))
    for h in (0, 1):
        d[h, brain.idx("Vis", h)] = amp
    return d


def make_trials(B, rng, p_dist=0.5, ctx=None, dist=None, xmax=1.0):
    """Each stream carries an analog sample value x in [-xmax, xmax]; distractor values d hit both streams mid-delay."""
    tr = dict(
        ctx=rng.integers(0, 2, B) if ctx is None else np.full(B, ctx),
        x=rng.uniform(-xmax, xmax, (B, 2)),
        d=rng.uniform(-1, 1, (B, 2)),
        dist=(rng.random(B) < p_dist) if dist is None else np.full(B, bool(dist)),
    )
    ar = np.arange(B)
    tr["target"] = tr["x"][ar, tr["ctx"]]
    tr["uncued"] = tr["x"][ar, 1 - tr["ctx"]]
    tr["dcued"] = tr["d"][ar, tr["ctx"]] * tr["dist"]
    return tr


def policy(net, name, ctx, tl=TL, t0=0.0, **c):
    """Return list of (t_start, knobs) for a batch with per-trial context ctx (B,)."""
    c = dict(DEF_CTRL, **c)
    b = net.b; B = len(ctx); N = b.N
    use = c["use"]
    t_s = t0 + tl["pre"]; t_d = t_s + tl["sample"]; t_r = t_d + tl["delay"]
    isnet = lambda n: (b.net == NETS.index(n))[None, :] * np.ones((B, 1), bool)
    vis = isnet("Vis")
    vis_c = vis & (b.hemi[None, :] == ctx[:, None]); vis_u = vis & ~vis_c
    cont = isnet("Cont") | isnet("DorsAttn"); mem = cont | isnet("Default"); mot = isnet("SomMot")

    def K(on, off, base_theta=True):
        """`on`: modules bound into the active route (common frequency + theta phase); `off`: gated out."""
        f = np.ones((B, N)); thA = np.zeros((B, N)); thP = np.zeros((B, N)); Q = np.zeros((B, N))
        if "th" in use:
            thA[:] = c["thA"] if base_theta else 0.0
            thP[:] = np.pi / 2; thP[on] = 0.0; thP[off] = np.pi
        if "f" in use:
            f[off] = c["detune"]
        if "Q" in use:
            Q[off] = c["Q"]
        return dict(f=f, thA=thA, thP=thP, Q=Q, P=np.zeros((B, N)))

    none = np.zeros((B, N), bool)
    if name.startswith("phys_"):
        # Physically constrained control: the controller can only inject current into subcortical nuclei.
        # open a hemisphere's thalamic gate = drive its striatum (striatum -| pallidum -| thalamus, disinhibition);
        # close it = drive its pallidum. Theta enters only at the hippocampi; every cortical frequency / phase effect
        # has to arise through the measured tracts and their delays.
        sub = lambda n: (b.net == NETS.index(n))[None, :] * np.ones((B, 1), bool)
        cued = b.hemi[None, :] == ctx[:, None]
        stri, pal, hip = sub("Striatum"), sub("Pallidum"), sub("HippAmyg")
        g = c.get("pgain", 1.0)

        def KP(open_, close_):
            P = np.zeros((B, N)); P[open_ & stri] = g; P[close_ & pal] = g
            thA = np.zeros((B, N)); thA[hip] = c.get("pth", 1.0) * g
            return dict(f=np.ones((B, N)), thA=thA, thP=np.zeros((B, N)), Q=np.zeros((B, N)), P=P)
        al = np.ones((B, N), bool)
        if name == "phys_sync":
            return [(t0, KP(al, none))]
        if name == "phys_isolation":
            return [(t0, KP(none, al))]
        if name == "phys_selective":
            return [(t0, KP(cued, ~cued))]
        if name == "phys_transient":
            return [(t0, KP(cued, ~cued)), (t_d + c["lag"], KP(none, al)), (t_r - c["lag"], KP(al, none))]
        raise ValueError(name)
    if name.startswith("thal_"):
        # Physically constrained control at nucleus resolution: the controller only injects current (+ = drive, - = inhibition,
        # standing in for pallidal / reticular GABAergic input) into individual thalamic nuclei; theta enters at the hippocampi.
        lab = np.array(b.labels); cued = b.hemi[None, :] == ctx[:, None]
        nuc = lambda *xs: np.isin(lab, [f"{s_}thal_{x}" for s_ in "LR" for x in xs])[None, :] * np.ones((B, 1), bool)
        vis_n, ctl_n, mem_n, mot_n = nuc("O"), nuc("PP", "lPF"), nuc("PP", "lPF", "mPF"), nuc("S", "mPM")
        hip = (b.net == NETS.index("HippAmyg"))[None, :] * np.ones((B, 1), bool)
        g = c.get("pgain", 1.0)

        def KT(up, down):
            P = np.zeros((B, N)); P[up] = g; P[down] = -g
            thA = np.zeros((B, N)); thA[hip] = c.get("pth", 1.0) * g
            return dict(f=np.ones((B, N)), thA=thA, thP=np.zeros((B, N)), Q=np.zeros((B, N)), P=P)
        alln = (b.net == NETS.index("Thal"))[None, :] * np.ones((B, 1), bool)
        if name == "thal_sync":
            return [(t0, KT(alln, none))]
        if name == "thal_isolation":
            return [(t0, KT(none, alln))]
        if name == "thal_selective":
            return [(t0, KT((vis_n & cued) | ctl_n | mot_n, vis_n & ~cued))]
        if name == "thal_transient":
            return [(t0, KT((vis_n & cued) | ctl_n, (vis_n & ~cued) | mot_n)), (t_d + c["lag"], KT(mem_n, vis_n | mot_n)), (t_r - c["lag"], KT(ctl_n | mot_n, vis_n))]
        raise ValueError(name)
    if name == "uncontrolled":
        return [(t0, K(none, none, base_theta=False))]
    if name == "persistent_sync":      # everything bound, all the time
        return [(t0, K(np.ones((B, N), bool), none))]
    if name == "persistent_isolation":  # every network on its own frequency / theta phase, all the time
        k = K(none, none)
        if "f" in use:
            k["f"] = (0.7 + 0.1 * b.net)[None, :] * np.ones((B, 1))
        if "th" in use:
            k["thP"] = (2 * np.pi * b.net / 7)[None, :] * np.ones((B, 1))
        return [(t0, k)]
    if name == "persistent_selective":  # cued route Vis_c-Cont-SomMot bound all the time, uncued stream gated out
        return [(t0, K(vis_c | cont | mot, vis_u))]
    if name in ("transient_selective", "transient_reset"):
        pre = [(t0, K(none, (mem | mot) if c.get("reset_mot", True) else mem)), (t0 + c.get("reset", 200.0), K(vis_c | cont, vis_u))] if name == "transient_reset" else []
        return (pre or [(t0, K(vis_c | cont, vis_u))]) + [   # (reset: flush memory/motor) -> encode: cued sensory -> control/memory
            (t_d + c["lag"], K(mem, vis)),                   # delay: sensory gate closed, memory protected
            (t_r - c["lag"], K(cont | mot, vis)),                  # response: memory -> motor
        ]
    raise ValueError(name)


def run_trials(net, tr, pol, drive, tl=TL, seed=0, rec="none", extra_windows=(), extra_stims=(), tile=1, **c):
    """tr: trial dict, or list of consecutive trial dicts simulated without reset (context switching)."""
    trs = tr if isinstance(tr, list) else [tr]
    B = len(trs[0]["ctx"]); Ttr = tl["pre"] + tl["sample"] + tl["delay"] + tl["resp"]
    segs, stims, wins = [], [], []
    for i, t in enumerate(trs):
        t0 = i * Ttr
        segs += policy(net, pol, t["ctx"], tl, t0, **c)
        ts = t0 + tl["pre"]; td = ts + tl["sample"]
        stims.append((ts, td, t["x"] @ drive))
        if t["dist"].any():
            d0 = td + tl["dist_on"]
            stims.append((d0, d0 + tl["dist_dur"], (t["d"] * t["dist"][:, None]) @ drive))
        wins.append((td + tl["delay"], td + tl["delay"] + tl["resp"]))
    r = net.run(Ttr * len(trs), B, segs, stims + list(extra_stims), seed=seed, rec=rec, windows=wins + list(extra_windows),
                init=getattr(net, "init", None), tile=tile)
    r["n_resp"] = len(wins)
    return r


def ridge_fit(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
    return mu, sd, w


def ridge_pred(m, X):
    mu, sd, w = m
    return np.c_[(X - mu) / sd, np.ones(len(X))] @ w


def corr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])
