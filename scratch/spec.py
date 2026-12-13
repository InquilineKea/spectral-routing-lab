import sys;sys.path.insert(0,'.')
import numpy as np, scipy.signal as ss
from lab.experiments import *
b=brain(); net=Net(b,**BASE).calibrate()
for thA in [0,0.25]:
    r=net.run(6000,4,[(0,net.knobs(thA=thA))],seed=1,init=net.init)
    E=r['E'][500:]  # 2ms
    f,P=ss.welch(E,fs=500,nperseg=512,axis=0); P=P.mean((1,2))
    print(thA,'peak',[(round(f[i],1),'%.2e'%P[i]) for i in np.argsort(P[1:])[::-1][:5]+1], 'gamma30-90 frac %.3f'%(P[(f>30)&(f<90)].sum()/P[1:].sum()), 'meanE %.3f sd %.3f'%(E.mean(),E.std()))
    print(' '.join('%.0f:%.1e'%(f[i],P[i]) for i in range(1,100,4)))
