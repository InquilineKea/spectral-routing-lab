"""Split each thalamus node into 8 nuclei using human tractography maps from the Brainnetome atlas (Fan et al. 2016).

BNA_SC_4D holds, for each of the 16 thalamic subregions (8 per hemisphere, labels 231-246, odd = left), a population
probabilistic-tractography map in MNI space (40 HCP subjects). Sampling each map inside the Schaefer-100 parcels and inside
the other subcortical nuclei gives every nucleus's connection profile; a thalamus edge of the MICs connectome is then divided
among that hemisphere's nuclei in proportion to these profiles (total thalamic weight per target is preserved).
"""
import os
import numpy as np

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "bna")
NUC = ["mPF", "mPM", "S", "rT", "PP", "O", "cT", "lPF"]   # medial prefrontal, premotor, sensory, rostral temporal, posterior parietal, occipital, caudal temporal, lateral prefrontal
BNA_SUB = dict(caud=(219, 227), pal=(221,), accumb=(223,), put=(225, 229), amyg=(211, 213), hippo=(215, 217))   # left labels; right = +1


def profiles():
    """(16, 100) cortical and (16, 12) subcortical profiles; rows: 8 left nuclei then 8 right; subcortical columns: L then R of BNA_SUB order."""
    f = f"{D}/thal_profiles.npz"
    if not os.path.exists(f):
        import nibabel as nib
        sc = nib.load(f"{D}/BNA_SC_4D.nii.gz").get_fdata(dtype=np.float32)
        sch = np.asarray(nib.load(f"{D}/Schaefer100_MNI_1mm.nii.gz").dataobj)[::2, ::2, ::2].astype(int)
        mpm = np.asarray(nib.load(f"{D}/BNA_MPM_thr25_1.25mm.nii.gz").dataobj).astype(int)
        ix = np.clip(np.round(np.arange(91) * 1.6).astype(int), 0, 144); iy = np.clip(np.round(np.arange(109) * 1.6).astype(int), 0, 172)
        mpm = mpm[np.ix_(ix, iy, ix)]                                   # nearest-neighbour onto the 2 mm grid
        order = [230 + 2 * k + h for h in (0, 1) for k in range(8)]     # 0-based volume index of each nucleus map
        C = np.array([[sc[..., v][sch == p + 1].mean() for p in range(100)] for v in order])
        S = np.array([[sc[..., v][np.isin(mpm, [l + h for l in ls])].mean() for h in (0, 1) for ls in BNA_SUB.values()] for v in order])
        np.savez(f, C=C, S=S)
    z = np.load(f)
    return z["C"], z["S"]


def split(W, L, labels, hemi, net, sign):
    """Expand 114-node matrices (weights W, lengths L, sign) so that Lthal / Rthal become 8 nuclei each (128 nodes)."""
    C, S = profiles()
    labels = list(labels); n = len(labels)
    names = list(BNA_SUB)
    P = np.zeros((16, n))                                                # profile of each nucleus over the old nodes
    P[:, :100] = C
    for j, l in enumerate(labels):
        if j >= 100 and l[1:] in names:
            P[:, j] = S[:, names.index(l[1:]) + 6 * (l[0] == "R")]
    th = [labels.index("Lthal"), labels.index("Rthal")]
    keep = [i for i in range(n) if i not in th]
    N = len(keep) + 16
    W2 = np.zeros((N, N)); L2 = np.zeros((N, N)); S2 = np.ones((N, N))
    k = len(keep)
    W2[:k, :k] = W[np.ix_(keep, keep)]; L2[:k, :k] = L[np.ix_(keep, keep)]; S2[:k, :k] = sign[np.ix_(keep, keep)]
    for h in (0, 1):
        sl = slice(k + 8 * h, k + 8 * h + 8); p = P[8 * h:8 * h + 8][:, keep] + 1e-9
        share = p / p.sum(0)                                             # (8, k): how a thalamus edge is divided among the nuclei
        W2[sl, :k] = share * W[th[h], keep]; W2[:k, sl] = (share * W[keep, th[h]]).T
        L2[sl, :k] = L[th[h], keep]; L2[:k, sl] = L[keep, th[h]][:, None]
        S2[sl, :k] = sign[th[h], keep]; S2[:k, sl] = sign[keep, th[h]][:, None]
    a, b_ = slice(k, k + 8), slice(k + 8, k + 16)                        # interhemispheric thalamic edge: spread evenly
    W2[a, b_] = W2[b_, a] = W[th[0], th[1]] / 64.0; L2[a, b_] = L2[b_, a] = L[th[0], th[1]]
    lab2 = [labels[i] for i in keep] + [f"{s}thal_{x}" for s in "LR" for x in NUC]
    hemi2 = np.r_[np.asarray(hemi)[keep], np.zeros(8, int), np.ones(8, int)]
    net2 = np.r_[np.asarray(net)[keep], np.full(16, 7)]
    return W2, L2, S2, lab2, hemi2, net2, C
