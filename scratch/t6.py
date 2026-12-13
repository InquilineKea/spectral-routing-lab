import sys;sys.path.insert(0,'.')
import numpy as np
from lab.model import DEFAULT,FE,FI
p=dict(DEFAULT,tauE=4.5,tauI=4.5,dt=0.25)
Ps=np.linspace(0,3.2,65)
E=np.full(len(Ps),0.1);I=E.copy();acc=np.zeros(len(Ps));mx=np.zeros(len(Ps))
for t in range(8000):
    dE=p['dt']/p['tauE']*(-E+FE(p['wEE']*E-p['wEI']*I+Ps,p));dI=p['dt']/p['tauI']*(-I+FI(p['wIE']*E-p['wII']*I,p));E=E+dE;I=I+dI
    if t>=4000: acc+=E/4000; mx=np.maximum(mx,E)
for a,b,c in zip(Ps,acc,mx): print('%.2f %.3f %.3f'%(a,b,c),end=' | ')
print()
for P in [0.5,0.6,0.7]:
  for s0 in [0.1,0.15]:
    for w in [0.6,0.8,1.0,1.2,1.5]:
        S=np.linspace(0,1,2001); g=np.interp(P+w*np.tanh(S/s0),Ps,acc)-S
        z=S[1:][np.sign(g[1:])!=np.sign(g[:-1])]
        print(P,s0,w,'fixed pts S:',np.round(z,3),'Peff',np.round(P+w*np.tanh(z/s0),2))
