"""Real human brain data.

source="mics": MICA-MICs (Royer et al. 2022), 50 healthy adults, per subject: diffusion-MRI tractography connectome
  (SIFT2 weights), mean tract length per edge, resting fMRI time series (TR 0.6 s) and qT1 microstructural profile
  covariance, in Schaefer-100 cortex + 14 FSL-FIRST subcortical nuclei. `subject=None` gives the group consensus.
source="hcp": HCP group-average SC/FC from the ENIGMA toolbox (cortex only, Euclidean delays) - the earlier substrate.
Regional neurochemistry: 19 PET receptor/transporter density maps (Hansen et al. 2022), cortex only.
"""
import os, glob
import numpy as np

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default", "Thal", "Striatum", "Pallidum", "HippAmyg"]
SCTX = ["Lthal", "Lcaud", "Lput", "Lpal", "Lhippo", "Lamyg", "Laccumb", "Rthal", "Rcaud", "Rput", "Rpal", "Rhippo", "Ramyg", "Raccumb"]
SCTX_NET = {"thal": 7, "caud": 8, "put": 8, "accumb": 8, "pal": 9, "hippo": 10, "amyg": 10}
TR = 0.6
CTX = [i for i in range(14, 116) if i not in (14, 65)]      # micapipe order: 14 subcortex, then 102 cortex incl. 2 medial-wall rows
ORDER = CTX + list(range(14))                               # ours: 100 cortex, then 14 subcortex


def _load(f):
    return np.loadtxt(f, delimiter=",") if "," in open(f).readline() else np.loadtxt(f)


def mics_cache():
    f = f"{D}/mics_cache.npz"
    if not os.path.exists(f):
        subs = sorted({os.path.basename(x)[:9] for x in glob.glob(f"{D}/mics/sub-*")})
        g = lambda s, k: _load(glob.glob(f"{D}/mics/{s}_*desc-{k}.txt")[0])
        sym = lambda a: a + a.T - np.diag(np.diag(a))
        sc = np.array([sym(g(s, "sc"))[np.ix_(ORDER, ORDER)] for s in subs], np.float32)
        el = np.array([sym(g(s, "edgeLength"))[np.ix_(ORDER, ORDER)] for s in subs], np.float32)
        mpc = np.array([np.delete(np.delete(sym(g(s, "mpc")), [0, 51], 0), [0, 51], 1) for s in subs], np.float32)
        ts = [g(s, "timeseries")[:, ORDER].astype(np.float32) for s in subs]
        np.savez_compressed(f, subs=subs, sc=sc, el=el, mpc=mpc, ts_len=[len(t) for t in ts], ts=np.concatenate(ts))
    z = np.load(f)
    cut = np.cumsum(z["ts_len"])[:-1]
    return dict(subs=list(z["subs"]), sc=z["sc"], el=z["el"], mpc=z["mpc"], ts=np.split(z["ts"], cut))


def _threshold(w, density):
    """Keep the strongest edges (probabilistic tractography is ~97% dense)."""
    iu = np.triu_indices(len(w), 1)
    thr = np.quantile(w[iu], 1 - density)
    out = np.where(w >= thr, w, 0.0); np.fill_diagonal(out, 0.0)
    return out


def _grad(A, sens, assoc):
    """Principal diffusion-map-like gradient of an affinity matrix, rank-normalised, oriented sensory(0)->association(1)."""
    A = A.copy()
    thr = np.percentile(A, 90, axis=1, keepdims=True); A[A < thr] = 0
    n = np.linalg.norm(A, axis=1, keepdims=True); A = (A @ A.T) / (n * n.T)
    Dg = A.sum(1); w, v = np.linalg.eigh(A / np.sqrt(np.outer(Dg, Dg)))
    cands = [v[:, -k] / np.sqrt(Dg) for k in (2, 3, 4)]       # pick the component that best separates sensory from association
    sep = [(g[assoc].mean() - g[sens].mean()) / g.std() for g in cands]
    k = int(np.argmax(np.abs(sep))); g = cands[k] * np.sign(sep[k])
    return g.argsort().argsort() / (len(g) - 1.0)


class Brain:
    def __init__(self, source="mics", subject=None, velocity=6.0, delay_bin=2.0, density=0.25, subcortex=True, hier="mpc", thal_nuclei=False):
        self.source, self.subject = source, subject
        clab = open(f"{D}/strucLabels_ctx_schaefer_100.csv").read().strip().split(",")
        hemi = [0 if l.split("_")[1] == "LH" else 1 for l in clab]
        net = [NETS.index(l.split("_")[2]) for l in clab]
        self.xyz = np.loadtxt(f"{D}/schaefer100_centroids.csv", delimiter=",", skiprows=1, usecols=(2, 3, 4))
        self.ts = None
        if source == "hcp":
            self.labels = clab
            self.SC = np.loadtxt(f"{D}/strucMatrix_ctx_schaefer_100.csv", delimiter=",")
            self.FC = np.loadtxt(f"{D}/funcMatrix_ctx_schaefer_100.csv", delimiter=",")
            self.length = np.linalg.norm(self.xyz[:, None] - self.xyz[None], axis=-1)
            self.fc_grad = _grad(self.FC, np.isin(net, [0, 1]), np.array(net) == 6)
            self.mpc_grad = self.fc_grad
        else:
            c = mics_cache(); self.subs = c["subs"]
            n = 114 if subcortex else 100
            self.labels = (clab + SCTX)[:n]
            hemi = (hemi + [0] * 7 + [1] * 7)[:n]
            net = (net + [SCTX_NET[s[1:]] for s in SCTX])[:n]
            gsc = np.log1p(c["sc"]).mean(0); gel = c["el"]; gw = (c["sc"] > 0)
            glen = (gel * gw).sum(0) / np.maximum(gw.sum(0), 1)
            fcs = np.array([np.corrcoef(t.T) for t in c["ts"]])
            self.FC_group = np.tanh(np.arctanh(np.clip(fcs, -0.999, 0.999)).mean(0))[:n, :n]
            if subject is None:
                sc, ln, self.FC, self.ts = gsc, glen, self.FC_group, c["ts"]
                mpc = c["mpc"].mean(0)
            else:
                i = subject if isinstance(subject, int) else self.subs.index(subject)
                sc, ln, self.FC, self.ts = np.log1p(c["sc"][i]), np.where(c["sc"][i] > 0, c["el"][i], glen), fcs[i][:n, :n], [c["ts"][i]]
                mpc = c["mpc"][i]
            self.ts = [t[:, :n] for t in self.ts]
            self.SC = _threshold(sc[:n, :n], density)
            self.length = ln[:n, :n]
            cn = np.array(net[:100])
            self.fc_grad = _grad(self.FC_group[:100, :100], np.isin(cn, [0, 1]), cn == 6)
            self.mpc_grad = _grad(np.nan_to_num(mpc), np.isin(cn, [0, 1]), cn == 6)
        self.N = len(self.labels)
        self.hemi = np.array(hemi); self.net = np.array(net)
        self.ctx = np.arange(self.N) < 100
        # PET receptor densities (cortex), z-scored across parcels; subcortex has no PET data here -> 0
        R = np.loadtxt(f"{D}/receptors/hansen_receptor_data_scale100.csv", delimiter=",")
        names = list(np.load(f"{D}/receptors/receptor_names_pet.npy", allow_pickle=True))
        self.receptor = {k: np.r_[(R[:, j] - R[:, j].mean()) / R[:, j].std(), np.zeros(self.N - 100)] for j, k in enumerate(names)}
        rk = lambda x: x.argsort().argsort() / (len(x) - 1.0)
        maps = dict(nmda=rk(self.receptor["NMDA"][:100]), mpc=self.mpc_grad, fc=self.fc_grad, none=np.full(100, 0.5))
        self.maps = {k: np.r_[v, np.zeros(self.N - 100)] for k, v in maps.items()}   # subcortex: no slow recurrence
        self.hier = self.maps[hier]
        # signed / directed projections for the basal-ganglia loop (tractography is undirected and unsigned):
        #   striatum and pallidum are GABAergic; striatum -> pallidum, pallidum -> thalamus only; no BG -> cortex output.
        S = np.ones((self.N, self.N))                    # S[i, j]: effect of source j on target i
        st, pa, th = self.net == 8, self.net == 9, self.net == 7
        S[:, st] = 0; S[np.ix_(pa, st)] = -1
        S[:, pa] = 0; S[np.ix_(th, pa)] = -1
        S[np.ix_(pa, self.ctx)] = 0                       # no direct cortico-pallidal drive
        self.sign = S
        self.thal_profile = None
        if thal_nuclei:                                   # 16 thalamic nuclei (Brainnetome tractography) instead of 2 thalamus nodes
            from .thalamus import split
            n0 = self.N
            self.SC, self.length, self.sign, self.labels, self.hemi, self.net, self.thal_profile = split(self.SC, self.length, self.labels, self.hemi, self.net, S)
            self.N = len(self.labels); self.ctx = np.arange(self.N) < 100
            pad = lambda v: np.r_[v, np.zeros(self.N - n0)]
            self.receptor = {k: pad(v) for k, v in self.receptor.items()}; self.maps = {k: pad(v) for k, v in self.maps.items()}; self.hier = self.maps[hier]
            self.FC = self.ts = None                      # no fMRI at nucleus resolution in MICs
        self.W = self.SC / self.SC.sum(1).mean()          # mean in-strength = 1
        self.velocity = velocity; self.delay_bin = delay_bin
        self.delay_ms = self.length / velocity
        self.dbin = np.maximum(1, np.round(self.delay_ms / delay_bin).astype(int))

    def idx(self, net, hemi=None):
        m = self.net == NETS.index(net)
        if hemi is not None:
            m &= self.hemi == hemi
        return np.where(m)[0]
