import os; os.environ["OMP_NUM_THREADS"]="1"
import sys, numpy as np
from multiprocessing import Pool
from lab.experiments import job
if __name__=="__main__":
    jobs=eval(sys.argv[1])
    with Pool(8) as p:
        for o in p.imap(job,jobs):
            print(o["pol"],o.get("ctrl"),o.get("net"),o.get("brain")," ".join(f"{k}={o[k]:.2f}" for k in ["motor_wm","memory_wm","visual_wm","motor_dist","memory_leak_distr","motor_leak_uncued","motor_gen_ctx","fc_within","fc_between","meanE"]),flush=True)
