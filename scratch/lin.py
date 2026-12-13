import sys, numpy as np, itertools, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool
from lab.fit import *
def f(kw):
    b = get_brain(); e = empirical(b)["fc"]; iu = np.triu_indices(b.N, 1); cu = np.triu_indices(100, 1)
    try:
        net = Net(b, **dict(BASE, **kw)).calibrate()
        fc, ev = linear_fc(net)
    except Exception as ex:
        return kw, None, str(ex)[:40]
    if fc is None: return kw, None, ev
    return kw, (np.corrcoef(fc[iu], e[iu])[0,1], np.corrcoef(fc[:100,:100][cu], e[:100,:100][cu])[0,1], fc[iu].mean()), ev
if __name__ == "__main__":
    grid = eval(sys.argv[1])
    with Pool(8) as p:
        for kw, s, ev in p.imap(f, grid):
            print(kw, "unstable/fail %s" % ev if s is None else "r=%.3f ctx=%.3f mean=%.3f ev=%.4f" % (*s, ev), flush=True)
