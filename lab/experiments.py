"""Task battery: working memory, distractor rejection, context switching, generalization, regime sweeps."""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from .data import Brain, NETS
from .model import Net
from .tasks import TL, make_trials, stream_drive, run_trials, ridge_fit, ridge_pred, corr

BASE = dict(P=1.3, wS0=1.0, wS1=4.5, sigma=0.06, tauE=4.5, tauI=4.5, dt=0.5, G=3.0, cffi=0.7)
POLICIES = ["uncontrolled", "persistent_sync", "persistent_isolation", "persistent_selective", "transient_selective"]
READ = {"motor": ["SomMot"], "memory": ["Cont", "Default"], "visual": ["Vis"]}
_b = {}


def brain(**kw):
    k = tuple(sorted(kw.items()))
    if k not in _b:
        _b[k] = Brain(**kw)
    return _b[k]


def ctrl(gain=1.0, use=("f", "th", "Q"), lag=50.0, **kw):
    kw.setdefault("pgain", gain)
    return dict(kw, thA=0.25 * gain, detune=max(0.2, 1 - 0.3 * gain), Q=1.0 * gain, lag=lag, use=tuple(use))


def dec(X, y, tr, te, lam=10.0):
    return ridge_pred(ridge_fit(X[tr], y[tr], lam), X[te])


def job(a):
    b = brain(**a.get("brain", {}))
    pol, seed = a["pol"], a["seed"]
    net = Net(b, **dict(BASE, **a.get("net", {}))).calibrate()
    drive = stream_drive(b, a.get("amp", 1.5))
    ck = ctrl(**a.get("ctrl", {}))
    rng = np.random.default_rng(1000 + seed)
    B = a.get("B", 512); h = B // 2
    tr = make_trials(B, rng)
    ts = TL["pre"]; td = ts + TL["sample"]
    ew = [(ts, td), (td + 500, td + 800)]
    r = run_trials(net, tr, pol, drive, seed=seed, extra_windows=ew, **ck)
    out = dict(a, kind=a.get("kind", "main"))
    I = lambda names: np.concatenate([b.idx(n) for n in names])
    train, test = np.arange(B) < h, np.arange(B) >= h
    nd, di = ~tr["dist"], tr["dist"]
    for rn, names in READ.items():
        for wi, wn in [(0, "resp"), (1, "enc"), (2, "delay")]:
            X = r["wE"][wi][:, I(names)]
            p = dec(X, tr["target"], train, test)
            out[f"{rn}_{wn}_tgt"] = corr(p, tr["target"][test])
            if wn != "resp":
                continue
            out[f"{rn}_wm"] = corr(p[nd[test]], tr["target"][test & nd])
            out[f"{rn}_dist"] = corr(p[di[test]], tr["target"][test & di])
            out[f"{rn}_acc"] = float((np.sign(p) == np.sign(tr["target"][test])).mean())
            out[f"{rn}_leak_uncued"] = corr(dec(X, tr["uncued"], train, test), tr["uncued"][test])
            out[f"{rn}_leak_distr"] = corr(dec(X, tr["dcued"], train & di, test & di), tr["dcued"][test & di])
            # generalization: across contexts (train on one stream, test on the other), across range, clean->distracted
            c0, c1 = tr["ctx"] == 0, tr["ctx"] == 1
            out[f"{rn}_gen_ctx"] = 0.5 * (corr(dec(X, tr["target"], c0, c1), tr["target"][c1])
                                         + corr(dec(X, tr["target"], c1, c0), tr["target"][c0]))
            inner = np.abs(tr["target"]) < 0.5
            pe = dec(X, tr["target"], inner, ~inner)
            out[f"{rn}_gen_range"] = corr(pe, tr["target"][~inner])
            out[f"{rn}_gen_range_slope"] = float(np.polyfit(tr["target"][~inner], pe, 1)[0])
            out[f"{rn}_gen_dist"] = corr(dec(X, tr["target"], nd, di), tr["target"][di])
    # across-trial co-fluctuation structure in the late delay: within- vs between-network coupling
    X = r["wE"][2]; C = np.corrcoef((X - X.mean(0)).T)
    same = b.net[:, None] == b.net[None]; off = ~np.eye(b.N, dtype=bool)
    out["fc_within"] = float(C[same & off].mean()); out["fc_between"] = float(C[~same].mean())
    out["meanE"] = float(r["wE"][0].mean())
    if a.get("switch", False):
        t1 = make_trials(B, rng, p_dist=0.0); t2 = make_trials(B, rng, p_dist=0.0)
        r2 = run_trials(net, [t1, t2], pol, drive, seed=seed + 500, **ck)
        sw = t1["ctx"] != t2["ctx"]
        for rn, names in READ.items():
            X = r2["wE"][1][:, I(names)]
            p = dec(X, t2["target"], train, test)
            out[f"{rn}_stay"] = corr(p[~sw[test]], t2["target"][test & ~sw])
            out[f"{rn}_switch"] = corr(p[sw[test]], t2["target"][test & sw])
            out[f"{rn}_intrusion"] = corr(dec(X, t1["target"], train, test), t1["target"][test])
    return out


def main(which):
    jobs = []
    S = range(6)
    if which in ("main", "all"):
        jobs += [dict(kind="main", pol=p, seed=s, switch=True) for p in POLICIES for s in S]
    if which in ("ablate", "all"):
        jobs += [dict(kind="ablate", pol=p, seed=s, switch=True, ctrl=dict(use=u))
                 for p in ["persistent_selective", "transient_selective"] for u in [("f",), ("th",), ("Q",), ("f", "th"), ("th", "Q"), ("f", "Q")]
                 for s in range(4)]
    if which in ("sweep", "all"):
        jobs += [dict(kind="sweep", pol=p, seed=s, net=dict(G=G), ctrl=dict(gain=g))
                 for p in ["persistent_sync", "persistent_isolation", "persistent_selective", "transient_selective"]
                 for G in [0.5, 1.5, 3.0, 5.0, 8.0] for g in [0.25, 0.5, 1.0, 1.5, 2.0] for s in range(3)]
        jobs += [dict(kind="sweep", pol="uncontrolled", seed=s, net=dict(G=G), ctrl=dict(gain=0.0))
                 for G in [0.5, 1.5, 3.0, 5.0, 8.0] for s in range(3)]
    PHYS = ["phys_sync", "phys_isolation", "phys_selective", "phys_transient"]
    if which == "mics":    # v2: individual-connectome group model with subcortex; abstract knobs vs subcortical-current-only control
        jobs += [dict(kind="main", pol=p, seed=s, switch=True, B=384) for p in POLICIES + PHYS for s in range(4)]
        jobs += [dict(kind="sweep", pol=p, seed=s, B=256, net=dict(G=G)) for p in ["uncontrolled", "persistent_sync", "persistent_selective", "transient_selective", "phys_selective", "phys_transient"]
                 for G in [1.5, 4.0] for s in range(2)]
        jobs += [dict(kind="pgain", pol=p, seed=s, B=256, ctrl=dict(pgain=g)) for p in ["phys_selective", "phys_transient"] for g in [0.5, 2.0, 4.0] for s in range(2)]
    if which == "thal":    # v3: thalamus split into 16 nuclei; control = current into individual nuclei
        TN = dict(thal_nuclei=True); THAL = ["thal_sync", "thal_isolation", "thal_selective", "thal_transient"]
        jobs += [dict(kind="main", pol=p, seed=s, switch=True, B=384, brain=TN, ctrl=dict(pgain=3.0 if p.startswith("thal") else 1.0)) for p in POLICIES + THAL for s in range(4)]
        jobs += [dict(kind="pgain", pol=p, seed=s, B=256, brain=TN, ctrl=dict(pgain=g)) for p in ["thal_selective", "thal_transient"] for g in [1.0, 2.0, 5.0] for s in range(2)]
        jobs += [dict(kind="sweep", pol=p, seed=s, B=256, brain=TN, net=dict(G=G), ctrl=dict(pgain=3.0 if p.startswith("thal") else 1.0))
                 for p in ["uncontrolled", "persistent_selective", "transient_selective", "thal_selective", "thal_transient"] for G in [1.5, 4.0] for s in range(2)]
    if which == "reset":
        jobs += [dict(kind="reset", pol="transient_reset", seed=s, switch=True, ctrl=dict(reset=r, reset_mot=m)) for r in [50.0, 100.0, 150.0, 200.0] for m in [True, False] for s in range(4)]
    if which in ("lag", "all"):
        jobs += [dict(kind="lag", pol="transient_selective", seed=s, ctrl=dict(lag=l)) for l in [0, 25, 50, 100, 150, 250] for s in range(4)]
    t = time.time(); res = []
    with Pool(8) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs)):
            res.append(o)
            if i % 20 == 0:
                print(i, len(jobs), "%.0fs" % (time.time() - t), flush=True)
            json.dump(res, open(f"results/tasks_{which}.json", "w"))
    print("done", time.time() - t)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
