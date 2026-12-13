import sys,time;sys.path.insert(0,'.')
import numpy as np
from lab.data import Brain
from lab.model import Net
from lab.tasks import *
b=Brain();net=Net(b,P=0.75,G=4,cffi=0.5,sigma=0.06,tauE=4.5,tauI=4.5,dt=0.5)
codes=item_codes(b); rng=np.random.default_rng(0)
for B in [64,384]:
    tr=make_trials(B,rng)
    for pol in ['uncontrolled','transient_selective']:
        t=time.time(); r=run_trials(net,tr,pol,codes,seed=1); print(B,pol,time.time()-t,flush=True)
