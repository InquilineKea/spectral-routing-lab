import sys, warnings
warnings.filterwarnings("ignore")
from lab.fit import *
if __name__ == "__main__":
    jobs = [dict(net=n, B=2, T=240.0) for n in eval(sys.argv[1])]
    run(jobs, "scan_" + sys.argv[2])
