import sys,time,itertools;sys.path.insert(0,'.')
import numpy as np
from multiprocessing import Pool
from lab.data import Brain,NETS
from lab.model import Net
from lab.tasks import *
b=Brain()
def job(kw):
    kw=dict(kw); amp=kw.pop('amp',1.0)
    base=dict(P=1.3,wS0=1.0,G=3,cffi=0.5,sigma=0.06,tauE=4.5,tauI=4.5,dt=0.5); base.update(kw)
    net=Net(b,**base).calibrate()
    codes=item_codes(b,amp=amp); rng=np.random.default_rng(0); B=512
    tr=make_trials(B,rng,dist=False); wins=[(t,t+100) for t in [300,500,600,800,1100,1400,1500]]
    stim=[(400,600,codes[0][tr['item'][:,0]]+codes[1][tr['item'][:,1]])]
    r=net.run(1600,B,None,stim,seed=1,rec='none',windows=wins,init=net.init)
    out=[str(kw)+' meanE '+' '.join('%.2f'%r['wE'][i].mean() for i in range(7))+' | assoc '+' '.join('%.2f'%r['wE'][i][:,b.hier>0.6].mean() for i in range(7))]
    for nm in ['Vis','Cont','Default','SomMot','all']:
        s=''
        for i in range(len(wins)):
            X=r['wE'][i][:,b.idx(nm)] if nm!='all' else r['wE'][i]; y=tr['item'][:,0]
            s+=' %.2f'%ridge_acc(ridge_fit(X[:256],y[:256],4,lam=10),X[256:],y[256:])
        out.append('%9s:'%nm+s)
    return '\n'.join(out)
if __name__=='__main__':
    jobs=[dict(G=G,cffi=c,wS1=w) for (G,c) in [(2,0.5),(4,1.0),(8,1.0)] for w in [3,4.5,6]]
    with Pool(8) as p:
        for r in p.imap(job,jobs): print(r,flush=True)
