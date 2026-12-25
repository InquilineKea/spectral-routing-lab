"""Causal perturbation atlas for the 128-node model (100 cortical parcels, 12 basal-ganglia / limbic nuclei, 16 thalamic nuclei).

Protocol. A perturbation is extra current into ONE subcortical node (the site) during a fixed window of the delayed-report
task. Every run holds a sham block and the perturbed blocks side by side: the same trials, the same initial state and the
same noise realisation (model.run(tile=...)), so perturbed - sham is a paired difference and is exactly zero at zero current.
The linear readouts are fitted once per (background policy, seed) on separate unperturbed trials and then frozen.
Controls: (1) paired sham (zero current); (2) diffuse sham, the same total energy sum(a_i^2)*duration spread over all 28
sites; (3) for theta-locked pulses, the mean over phases (same pulses, same energy, only the phase differs).
Everything is a deterministic function of (stage, background, seed): python -m lab.perturb run <stage>.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, sys, time, hashlib
import numpy as np
from multiprocessing import Pool
from .data import Brain
from .model import Net
from .tasks import TL, make_trials, run_trials, stream_drive, ridge_fit, ridge_pred, corr
from .experiments import BASE, READ, ctrl

OUT = "results/atlas"
NT, NTRAIN = 128, 384                       # test trials per block, readout-training trials
EPOCHS = dict(pre=(200., 400.), sample=(400., 600.), early_delay=(600., 800.), distractor=(900., 1100.),
              late_delay=(1200., 1400.), response=(1400., 1600.))
THETA_T = 1000.0 / 6.0                      # model theta period (ms); pulses: 4 cycles x 25 ms inside the delay
PULSE = dict(t0=700.0, n=4, dur=25.0)
BG = dict(uncontrolled=dict(), thal_transient=dict(pgain=3.0), phys_selective=dict(pgain=2.0), transient_selective=dict())
SEEDS = [0, 1, 2]
RD = ["motor", "memory"]
_b = None


def brain():
    global _b
    if _b is None:
        _b = Brain(thal_nuclei=True)
    return _b


def sites():
    b = brain()
    return [(b.labels[i], i) for i in range(100, b.N)]


def stage_conditions(stage):
    """The reproducible protocol: list of dicts (site, win=(t0,t1) or phase, amp)."""
    S = [s for s, _ in sites()] + ["diffuse"]
    if stage == "site_epoch":      # where x when, both polarities
        return [dict(site=s, epoch=e, amp=a) for s in S for e in EPOCHS for a in (2.0, -2.0)]
    if stage == "energy":          # control energy: amplitude sweep at two epochs (amp +-2 comes from site_epoch)
        return [dict(site=s, epoch=e, amp=a) for s in S for e in ("sample", "late_delay") for a in (-4.0, -1.0, -0.5, 0.5, 1.0, 4.0)]
    if stage == "phase":           # theta-locked pulse trains during the delay
        return [dict(site=s, phase=k / 8.0, amp=4.0) for s in S for k in range(8)]
    if stage == "switch":          # two consecutive trials; perturb before / during the second sample
        return [dict(site=s, epoch=e, amp=a, t_off=1600.0) for s in S for e in ("pre", "sample") for a in (2.0, -2.0)]
    raise ValueError(stage)


def cond_stims(c, B, blk):
    """Perturbation of condition c as stims for trials of block blk (rows blk*NT:(blk+1)*NT)."""
    b = brain(); x = np.zeros((B, b.N)); rows = slice(blk * NT, (blk + 1) * NT)
    if c["site"] == "diffuse":
        x[rows, 100:] = c["amp"] / np.sqrt(b.N - 100)
    else:
        x[rows, b.labels.index(c["site"])] = c["amp"]
    if "phase" in c:
        t = [PULSE["t0"] + (c["phase"] + n) * THETA_T for n in range(PULSE["n"])]
        return [(a, a + PULSE["dur"], x) for a in t]
    t0, t1 = EPOCHS[c["epoch"]]; o = c.get("t_off", 0.0)
    return [(t0 + o, t1 + o, x)]


def energy(c):
    return c["amp"] ** 2 * (PULSE["n"] * PULSE["dur"] if "phase" in c else 200.0)


def _net():
    return Net(brain(), **BASE).calibrate()


def _I(names):
    return np.concatenate([brain().idx(n) for n in names])


def reference(a):
    """Frozen readouts for (bg, seed), fitted on unperturbed trials. Returns dict of ridge models."""
    bg, seed, seq = a["bg"], a["seed"], a.get("seq", False)
    net = _net(); drive = stream_drive(brain(), 1.5); rng = np.random.default_rng(6000 + seed)
    ck = ctrl(**BG[bg]); M = {}
    if not seq:
        tr = make_trials(NTRAIN, rng); r = run_trials(net, tr, bg, drive, seed=seed + 100, **ck); X = r["wE"][0]; di = tr["dist"]
        for rn in RD:
            Z = X[:, _I(READ[rn])]
            M[rn, "tgt"] = ridge_fit(Z, tr["target"], 10.0); M[rn, "unc"] = ridge_fit(Z, tr["uncued"], 10.0)
            M[rn, "dis"] = ridge_fit(Z[di], tr["dcued"][di], 10.0)
            for cx in (0, 1):
                M[rn, "ctx%d" % cx] = ridge_fit(Z[tr["ctx"] == cx], tr["target"][tr["ctx"] == cx], 10.0)
    else:
        t1 = make_trials(NTRAIN, rng, p_dist=0.0); t2 = make_trials(NTRAIN, rng, p_dist=0.0)
        r = run_trials(net, [t1, t2], bg, drive, seed=seed + 100, **ck); X = r["wE"][1]
        for rn in RD:
            Z = X[:, _I(READ[rn])]
            M[rn, "tgt"] = ridge_fit(Z, t2["target"], 10.0); M[rn, "old"] = ridge_fit(Z, t1["target"], 10.0)
    return (bg, seed), M


def chunk(a):
    """One run: sham block + len(conds) perturbed blocks with identical trials and noise."""
    bg, seed, conds, M, seq = a["bg"], a["seed"], a["conds"], a["M"], a.get("seq", False)
    b = brain(); net = _net(); drive = stream_drive(b, 1.5); ck = ctrl(**BG[bg]); C = len(conds) + 1; B = C * NT
    rng = np.random.default_rng(5000 + seed)
    rep = lambda tr: {k: np.concatenate([v] * C) for k, v in tr.items()}
    es = [s for i, c in enumerate(conds) for s in cond_stims(c, B, i + 1)]
    if not seq:
        tr = make_trials(NT, rng)
        ew = list(EPOCHS.values())
        r = run_trials(net, rep(tr), bg, drive, seed=seed, extra_windows=ew, extra_stims=es, tile=C, **ck)
    else:
        tr1 = make_trials(NT, rng, p_dist=0.0); tr = make_trials(NT, rng, p_dist=0.0)
        r = run_trials(net, [rep(tr1), rep(tr)], bg, drive, seed=seed, extra_stims=es, tile=C, **ck)
    nresp = r["n_resp"]; X = r["wE"][nresp - 1].reshape(C, NT, b.N)
    W = r["wE"][nresp:].reshape(-1, C, NT, b.N) if not seq else None
    out = []
    for i in range(C):
        o = {}
        for rn in RD:
            Z = X[i][:, _I(READ[rn])]; p = ridge_pred(M[rn, "tgt"], Z); p0 = ridge_pred(M[rn, "tgt"], X[0][:, _I(READ[rn])])
            o[rn + "_shift"] = float(np.sqrt(((p - p0) ** 2).mean())); o[rn + "_bias"] = float((p - p0).mean())
            if not seq:
                nd, di = ~tr["dist"], tr["dist"]
                o[rn + "_wm"] = corr(p[nd], tr["target"][nd]); o[rn + "_dist"] = corr(p[di], tr["target"][di])
                o[rn + "_leak_uncued"] = corr(ridge_pred(M[rn, "unc"], Z), tr["uncued"])
                o[rn + "_leak_distr"] = corr(ridge_pred(M[rn, "dis"], Z)[di], tr["dcued"][di])
                c0, c1 = tr["ctx"] == 0, tr["ctx"] == 1
                o[rn + "_gen_ctx"] = 0.5 * (corr(ridge_pred(M[rn, "ctx0"], Z)[c1], tr["target"][c1]) + corr(ridge_pred(M[rn, "ctx1"], Z)[c0], tr["target"][c0]))
            else:
                sw = tr1["ctx"] != tr["ctx"]
                o[rn + "_stay"] = corr(p[~sw], tr["target"][~sw]); o[rn + "_switch"] = corr(p[sw], tr["target"][sw])
                o[rn + "_intrusion"] = corr(ridge_pred(M[rn, "old"], Z), tr1["target"])
        o["dE_resp"] = (X[i] - X[0]).mean(0).astype(np.float32)
        if i and not seq and "epoch" in conds[i - 1]:
            k = list(EPOCHS).index(conds[i - 1]["epoch"]); o["dE_stim"] = (W[k, i] - W[k, 0]).mean(0).astype(np.float32)
        out.append(o)
    return a["id"], out


def run(stage, bgs, seeds=SEEDS, per=15, nproc=8, tag=""):
    os.makedirs(OUT, exist_ok=True); conds = stage_conditions(stage); seq = stage == "switch"; t = time.time()
    with Pool(nproc) as p:
        refs = dict(p.map(reference, [dict(bg=g, seed=s, seq=seq) for g in bgs for s in seeds]))
        jobs = [dict(id=(g, s, k), bg=g, seed=s, conds=conds[k:k + per], M=refs[g, s], seq=seq)
                for g in bgs for s in seeds for k in range(0, len(conds), per)]
        res = {}
        for n, (i, o) in enumerate(p.imap_unordered(chunk, jobs)):
            res[i] = o; print(stage, n + 1, len(jobs), "%.0fs" % (time.time() - t), flush=True)
    keys = [k for k in res[jobs[0]["id"]][0] if not k.startswith("dE")]
    Y = np.zeros((len(bgs), len(seeds), len(conds), len(keys)), np.float32); Y0 = np.zeros((len(bgs), len(seeds), len(keys)), np.float32)
    N = brain().N; dR = np.zeros((len(bgs), len(seeds), len(conds), N), np.float32); dS = np.zeros_like(dR)
    for (g, s, k), o in res.items():
        gi, si = bgs.index(g), seeds.index(s)
        Y0[gi, si] = [o[0][q] for q in keys]
        for j, oc in enumerate(o[1:]):
            Y[gi, si, k + j] = [oc[q] for q in keys]; dR[gi, si, k + j] = oc["dE_resp"]
            if "dE_stim" in oc:
                dS[gi, si, k + j] = oc["dE_stim"]
    np.savez_compressed(f"{OUT}/{stage}{tag}.npz", Y=Y, Y0=Y0, dE_resp=dR, dE_stim=dS)
    json.dump(dict(stage=stage, bgs=bgs, seeds=seeds, keys=keys, conds=conds, energy=[energy(c) for c in conds], n_test=NT, n_train=NTRAIN,
                   epochs=EPOCHS, pulse=PULSE, base=BASE, bg_ctrl=BG, sha=hashlib.sha256(Y.tobytes()).hexdigest()), open(f"{OUT}/{stage}{tag}.json", "w"), indent=0)
    return Y


def load(stage):
    z = np.load(f"{OUT}/{stage}.npz"); m = json.load(open(f"{OUT}/{stage}.json"))
    return m, {k: z[k] for k in z.files}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        st = sys.argv[2]
        bgs = sys.argv[3].split(",") if len(sys.argv) > 3 else dict(site_epoch=["uncontrolled", "thal_transient", "phys_selective"], energy=["thal_transient"],
                                                                    phase=["thal_transient", "phys_selective"], switch=["thal_transient"])[st]
        run(st, bgs, seeds=[int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else SEEDS, tag=sys.argv[5] if len(sys.argv) > 5 else "")
    if sys.argv[1] == "selftest":     # zero current reproduces the sham exactly; a chunk is bit-reproducible
        _, M = reference(dict(bg="thal_transient", seed=0))
        c = [dict(site="Lthal_O", epoch="sample", amp=0.0), dict(site="Lthal_O", epoch="sample", amp=2.0)]
        o1 = chunk(dict(id=0, bg="thal_transient", seed=0, conds=c, M=M))[1]; o2 = chunk(dict(id=0, bg="thal_transient", seed=0, conds=c[::-1], M=M))[1]
        print("zero-current max |dE|:", float(np.abs(o1[1]["dE_resp"]).max()), "| amp 2 max |dE|:", float(np.abs(o1[2]["dE_resp"]).max()))
        print("reproducible across block order:", bool(np.allclose(o1[2]["dE_resp"], o2[1]["dE_resp"], atol=1e-7)), "| sham motor_wm", o1[0]["motor_wm"], "pert", o1[2]["motor_wm"])
