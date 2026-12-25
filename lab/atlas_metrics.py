"""Analytic per-site predictors for the perturbation atlas (128-node model). One row per subcortical site.

structural   strength (total, undirected), cortical strength (undirected) and the model's directed signed out-weight to
             cortex; average / modal controllability (Gu et al. 2015); finite-horizon output-controllability towards the
             readout networks (energy the readout receives from a unit impulse at the site under dx/dt=(A-I)x).
harmonics    weight of the site in the 10 lowest connectome harmonics; harmonic-smoothed reach to the readout networks.
linearised   Jacobian of the delay-free model around its equilibrium under each background policy's sample-epoch knobs:
             transient gain of an impulse at the site beyond the leading eigenvalue (non-normal amplification), the same
             restricted to readout networks (lin_gain_*), and the mean impulse response over the first 25 ms (about one gamma
             cycle; the equilibrium is Hopf-unstable, so longer horizons are dominated by the growing modes) as the
             linear prediction of the cortical response pattern.
"""
import json
import numpy as np, scipy.linalg as sl
from .analysis import harmonics, controllability, fixed_point, jacobian
from .tasks import policy
from .experiments import ctrl, READ
from . import perturb as P


def structural(b):
    A, avg, modal = controllability(b); N = b.N; lam, V = harmonics(b)
    Ac = A - np.eye(N); ts = np.linspace(0, 4, 200); Ph = sl.expm(Ac * (ts[1] - ts[0])); M = np.eye(N)
    out = dict(strength=b.W.sum(1), ctx_strength=b.W[:100].sum(0), avg_ctrl=avg, modal_ctrl=modal, harm_low10=(V[:, 1:11] ** 2).sum(1))
    acc = {rn: np.zeros(N) for rn in P.RD}
    for _ in ts:
        for rn in P.RD:
            acc[rn] += (M[P._I(READ[rn])] ** 2).sum(0) * (ts[1] - ts[0])
        M = M @ Ph
    Hs = V[:, :11] @ V[:, :11].T                 # projector on the 11 smoothest harmonics
    for rn in P.RD:
        out["out_ctrl_" + rn] = acc[rn]; out["harm_reach_" + rn] = np.abs(Hs[P._I(READ[rn])]).sum(0)
    return out


def linear(b, net, bg):
    """Non-normal transient gain and predicted response pattern for an E-current impulse / step at every node."""
    k = {a: v[0] for a, v in policy(net, bg, np.array([0]), **ctrl(**P.BG[bg]))[0][1].items()}
    k = dict(k, thA=np.zeros(b.N)); N = b.N
    fp = fixed_point(net, k); J, Bin = jacobian(net, k, fp)
    ev = np.linalg.eigvals(J); lam = ev.real.max()
    ts = np.arange(1.0, 201.0, 1.0); Ph = sl.expm(J); M = Ph.copy()
    gain = np.zeros(N); gro = {rn: np.zeros(N) for rn in P.RD}; step = np.zeros((N, N))
    for t in ts:
        R = M @ Bin * np.exp(-lam * t)            # impulse responses with the leading growth rate removed
        gain = np.maximum(gain, np.linalg.norm(R, axis=0) / np.linalg.norm(Bin, axis=0))
        for rn in P.RD:
            gro[rn] = np.maximum(gro[rn], np.linalg.norm(R[P._I(READ[rn])], axis=0))
        if t <= 25:
            step += (M @ Bin)[:N] / 25.0
        M = M @ Ph
    W, _ = net.Weff()
    out = dict(nn_excess_gain=gain, input_gain=np.diag(Bin[:N]), directed_ctx_weight=np.abs(W[:100]).sum(0), lin_resp_25ms=np.linalg.norm(step[:100], axis=0))
    for rn in P.RD:
        out["lin_gain_" + rn] = gro[rn]
    return out, step, dict(spectral_abscissa=float(lam), n_unstable=int((ev.real > 0).sum()), fp_meanE=float(fp[0].mean()))


if __name__ == "__main__":
    b = P.brain(); net = P._net(); S = structural(b); sub = np.arange(100, b.N)
    res = dict(sites=[b.labels[i] for i in sub], structural={k: v[sub].tolist() for k, v in S.items()}, linear={}, info={})
    steps = {}
    for bg in ["uncontrolled", "thal_transient", "phys_selective"]:
        o, step, info = linear(b, net, bg)
        res["linear"][bg] = {k: v[sub].tolist() for k, v in o.items()}; res["info"][bg] = info; steps[bg] = step[:, sub].astype(np.float32)
        print(bg, info, flush=True)
    json.dump(res, open(f"{P.OUT}/metrics.json", "w")); np.savez_compressed(f"{P.OUT}/linear_step.npz", **steps)
