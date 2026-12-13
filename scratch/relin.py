import sys,json;sys.path.insert(0,'.')
import numpy as np
from lab.analysis import *
b=brain(); net=Net(b,**BASE).calibrate()
lin,evs=linear_report(b,net)
r=json.load(open('results/analysis.json')); r['linear']=lin; json.dump(r,open('results/analysis.json','w'),indent=1)
a=dict(np.load('results/analysis_arrays.npz')); a.update({'ev_'+k:v for k,v in evs.items()}); np.savez('results/analysis_arrays.npz',**a)
f=lambda d:{k:(round(v,3) if isinstance(v,float) else v) for k,v in d.items()}
for k,v in lin.items():
    if k=='G_scan':
        for g,o in v.items(): print('G',g,f(o))
    else: print(k,f(v))
