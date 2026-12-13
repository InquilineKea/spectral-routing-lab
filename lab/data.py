"""Real human connectome: HCP group-average SC/FC (Schaefer-100, Yeo-7), from the ENIGMA toolbox."""
import os
import numpy as np

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
NETS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


class Brain:
    def __init__(self, velocity=6.0, delay_bin=2.0):
        self.SC = np.loadtxt(f"{D}/strucMatrix_ctx_schaefer_100.csv", delimiter=",")
        self.FC = np.loadtxt(f"{D}/funcMatrix_ctx_schaefer_100.csv", delimiter=",")
        self.labels = open(f"{D}/strucLabels_ctx_schaefer_100.csv").read().strip().split(",")
        xyz = np.loadtxt(f"{D}/schaefer100_centroids.csv", delimiter=",", skiprows=1, usecols=(2, 3, 4))
        names = [l.split(",")[1] for l in open(f"{D}/schaefer100_centroids.csv").read().strip().split("\n")[1:]]
        assert [n.split("_")[1:3] for n in names] == [l.split("_")[1:3] for l in self.labels]
        self.xyz = xyz
        self.N = len(self.labels)
        self.hemi = np.array([0 if l.split("_")[1] == "LH" else 1 for l in self.labels])
        self.net = np.array([NETS.index(l.split("_")[2]) for l in self.labels])
        self.W = self.SC / self.SC.sum(1).mean()          # mean in-strength = 1
        self.dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)  # mm
        self.delay_ms = self.dist / velocity
        self.delay_bin = delay_bin
        self.dbin = np.maximum(1, np.round(self.delay_ms / delay_bin).astype(int))
        self.hier = self._gradient()

    def idx(self, net, hemi=None):
        m = self.net == NETS.index(net)
        if hemi is not None:
            m &= self.hemi == hemi
        return np.where(m)[0]

    def _gradient(self):
        """Principal sensory-association gradient of the empirical FC (simplified Margulies 2016)."""
        F = self.FC.copy()
        thr = np.percentile(F, 90, axis=1, keepdims=True)
        F[F < thr] = 0
        n = np.linalg.norm(F, axis=1, keepdims=True)
        A = (F @ F.T) / (n * n.T)
        Dg = A.sum(1)
        M = A / np.sqrt(np.outer(Dg, Dg))
        w, v = np.linalg.eigh(M)
        g = v[:, -2] / np.sqrt(Dg)
        sens = np.isin(self.net, [0, 1])
        if g[sens].mean() > g[self.net == 6].mean():
            g = -g
        r = g.argsort().argsort() / (self.N - 1.0)
        return r  # rank-normalised hierarchy level in [0,1]
