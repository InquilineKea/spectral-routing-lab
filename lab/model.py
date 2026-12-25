"""Delayed Wilson-Cowan E-I neural-mass network with a slow recurrent (NMDA-like) variable.

Per region i (batched over trials b):
  (BG: striatum->pallidum and pallidum->thalamus enter as -G gBG W E_j; regional wEE_i, wEI_i from PET NMDA / GABA-A.)
  tau_E/f_i dE/dt = -E + F_E(wEE E + wS_i s0 tanh((S-Sref_i)/s0) - wEI I + G sum_j W_ij E_j(t-d_ij) + P_i + theta_i(t) + stim + noise)
  tau_I/f_i dI/dt = -I + F_I(wIE E - wII I + c_ffi G sum_j W_ij E_j(t-d_ij) + Q_i)
  tau_S     dS/dt = -S + E
Control knobs (per region, piecewise-constant in time): f (frequency scale), theta amplitude/phase, Q (inhibition), P.
"""
import numpy as np

DEFAULT = dict(
    wEE=16.0, wEI=12.0, wIE=15.0, wII=3.0, aE=1.3, thE=4.0, aI=2.0, thI=3.7,
    tauE=6.0, tauI=6.0, tauS=150.0, wS0=0.0, wS1=0.0, s0=0.15, P=0.6, Q=0.0, G=1.0, cffi=0.0,
    sigma=0.25, tau_n=5.0, f_theta=6.0, dt=0.25,
    hetI=0.0,                 # regional inhibition onto E scaled by PET GABA-A density: wEI_i = wEI (1 + hetI z_i)
    hetE=0.0,                 # regional recurrent excitation scaled by PET NMDA density: wEE_i = wEE (1 + hetE z_i)
    gThal=1.0,                # gain on thalamus->cortex weights (tractography counts streamlines, not synaptic efficacy)
    gBG=1.0,                  # gain of the GABAergic striatum->pallidum->thalamus projections
    P_pal=1.0, P_str=-0.5,    # pallidum tonically active, striatum quiet at rest (added to P)
)


def FE(x, p):
    return 1.0 / (1.0 + np.exp(-p["aE"] * (x - p["thE"])))


def FI(x, p):
    return 1.0 / (1.0 + np.exp(-p["aI"] * (x - p["thI"])))


class Net:
    def __init__(self, brain, **kw):
        self.b = brain
        self.p = dict(DEFAULT, **kw)
        ratio = brain.delay_bin / self.p["dt"]
        self.dsteps = np.round(brain.dbin * ratio).astype(int)
        self.bins = np.unique(self.dsteps[brain.W > 0])
        Wexc = brain.W * (brain.sign > 0); Winh = brain.W * (brain.sign < 0)
        Wexc = Wexc * np.where((brain.net == 7)[None, :] & brain.ctx[:, None], self.p["gThal"], 1.0)   # thalamocortical gain
        self.Wk = [np.ascontiguousarray((Wexc * (self.dsteps == k)).T) for k in self.bins]
        self.maxd = int(self.bins.max()) + 1
        self.Winh = np.ascontiguousarray(Winh.T) if Winh.any() else None     # short local BG projections: one common delay
        self.dinh = int(np.median(self.dsteps[Winh > 0])) if Winh.any() else 1
        z = brain.receptor
        self.wEI = self.p["wEI"] * (1 + self.p["hetI"] * z["GABAa"]); self.wEE = self.p["wEE"] * (1 + self.p["hetE"] * z["NMDA"])
        self.Pv = self.p["P"] + self.p["P_pal"] * (brain.net == 9) + self.p["P_str"] * (brain.net == 8)
        self.wS = self.p["wS0"] + self.p["wS1"] * brain.hier
        self.Sref = np.zeros(brain.N)

    def Weff(self):
        """Delay-free effective coupling onto E (signed) and its excitatory part (drives feed-forward inhibition)."""
        b, p = self.b, self.p
        Wp = p["G"] * b.W * (b.sign > 0) * np.where((b.net == 7)[None, :] & b.ctx[:, None], p["gThal"], 1.0)
        return Wp - p["G"] * p["gBG"] * b.W * (b.sign < 0), Wp

    def calibrate(self, T=2000.0, B=8, seed=123):
        """Set the slow-feedback set point Sref to each region's resting mean rate (feedback is zero at rest)."""
        w = self.wS; self.wS = 0 * w
        r = self.run(T, B, seed=seed, rec="none", windows=[(T / 2, T)])
        self.wS = w; self.Sref = r["wE"][0].mean(0)
        self.init = tuple(x[:1] for x in r["final"])
        return self

    def knobs(self, **kw):
        N = self.b.N
        k = dict(f=np.ones(N), thA=np.zeros(N), thP=np.zeros(N), Q=np.zeros(N), P=np.zeros(N))
        for a, v in kw.items():
            k[a] = np.asarray(v, float) * np.ones(N)
        return k

    def run(self, T, B=1, segments=None, stims=(), seed=0, rec_dt=2.0, rec="full", windows=(), init=None, noise=True, tile=1):
        """segments: list of (t_start_ms, knobs dict), sorted. stims: list of (t0, t1, array (B,N) or (N,)) added to E input.
        rec='full' -> E trace (nt,B,N) at rec_dt; windows: list of (t0,t1) -> window means of E and S."""
        p, N = self.p, self.b.N
        dt = p["dt"]
        rng = np.random.default_rng(seed)
        nT = int(round(T / dt))
        segments = segments or [(0.0, self.knobs())]
        seg_steps = [int(round(s[0] / dt)) for s in segments]
        stims = [(int(round(a / dt)), int(round(b_ / dt)), np.asarray(x, np.float64)) for a, b_, x in stims]
        if init is None:
            E = 0.1 + 0.02 * rng.random((B, N)); I = 0.1 + 0.02 * rng.random((B, N)); S = E.copy()
        else:
            E, I, S = [np.repeat(x, B, 0) if len(x) == 1 else x.copy() for x in init]
        buf = np.repeat(E[None], self.maxd, 0)
        xi = np.zeros((B, N))
        rs = int(round(rec_dt / dt))
        out = np.empty((nT // rs, B, N), np.float32) if rec == "full" else None
        wst = [(int(round(a / dt)), int(round(b_ / dt))) for a, b_ in windows]
        wE = np.zeros((len(wst), B, N)); wSm = np.zeros((len(wst), B, N))
        a_n = dt / p["tau_n"]; s_n = p["sigma"] * np.sqrt(2 * a_n) if noise else 0.0
        w_th = 2 * np.pi * p["f_theta"] / 1000.0
        si = -1; k = None
        for t in range(nT):
            while si + 1 < len(segments) and seg_steps[si + 1] <= t:
                si += 1; k = segments[si][1]
                aE = dt * k["f"] / p["tauE"]; aI = dt * k["f"] / p["tauI"]
            net = 0.0
            for d, Wk in zip(self.bins, self.Wk):
                net = net + buf[(t - d) % self.maxd] @ Wk
            net = net * p["G"]
            inh = (buf[(t - self.dinh) % self.maxd] @ self.Winh) * (p["G"] * p["gBG"]) if self.Winh is not None else 0.0
            xi += -a_n * xi + s_n * (rng.standard_normal((B, N)) if tile == 1 else np.tile(rng.standard_normal((B // tile, N)), (tile, 1)))   # tile>1: identical noise in each block of B/tile trials (paired shams)
            xE = self.wEE * E + self.wS * p["s0"] * np.tanh((S - self.Sref) / p["s0"]) - self.wEI * I + net - inh + self.Pv + k["P"] + xi
            if k["thA"].any():
                xE = xE + k["thA"] * np.cos(w_th * t * dt + k["thP"])
            for a, b_, x in stims:
                if a <= t < b_:
                    xE = xE + x
            xI = p["wIE"] * E - p["wII"] * I + p["Q"] + k["Q"] + p["cffi"] * net
            dE = aE * (-E + FE(xE, p)); dI = aI * (-I + FI(xI, p))
            S += dt / p["tauS"] * (E - S)
            E = E + dE; I = I + dI
            buf[t % self.maxd] = E
            if out is not None and t % rs == 0 and t // rs < len(out):
                out[t // rs] = E
            for j, (a, b_) in enumerate(wst):
                if a <= t < b_:
                    wE[j] += E / (b_ - a); wSm[j] += S / (b_ - a)
        return dict(E=out, wE=wE, wS=wSm, final=(E, I, S), rec_dt=rec_dt)
