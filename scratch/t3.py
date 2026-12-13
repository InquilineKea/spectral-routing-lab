import sys,time;sys.path.insert(0,'.')
import numpy as np
from multiprocessing import Pool
from lab.data import Brain,NETS
from lab.model import Net
from lab.tasks import *
b=Brain()
def job(a):
    pol,kw=a; kw=dict(kw); amp=kw.pop('amp',1.5); ck=kw.pop('ck',{})
    base=dict(P=1.3,wS0=1.0,wS1=4.5,sigma=0.06,tauE=4.5,tauI=4.5,dt=0.5); base.update(kw)
    net=Net(b,**base).calibrate()
    codes=item_codes(b,amp=amp); rng=np.random.default_rng(0); B=512
    tr=make_trials(B,rng); r=run_trials(net,tr,pol,codes,seed=1,**ck)
    out=['%-22s %s %s'%(pol,kw,ck),'E@resp vis %.2f assoc %.2f mot %.2f'%(r['wE'][0][:,b.net==0].mean(),r['wE'][0][:,b.hier>0.6].mean(),r['wE'][0][:,b.net==1].mean())]
    half=B//2; ar=np.arange(B)
    for nm in ['Default','SomMot']:
        X=r['wE'][0][:,b.idx(nm)]
        s=''
        for lab,y,m in [('tgt',tr['target'],np.ones(B,bool)),('tgt|nodist',tr['target'],~tr['dist']),('tgt|dist',tr['target'],tr['dist']),('uncued',tr['item'][ar,1-tr['ctx']],np.ones(B,bool)),('distr',tr['ditem'][ar,tr['ctx']],tr['dist'])]:
            tm=m.copy(); tm[half:]=False; te=m.copy(); te[:half]=False
            s+=' %s %.2f'%(lab,ridge_acc(ridge_fit(X[tm],y[tm],4,lam=10),X[te],y[te]))
        out.append(nm+':'+s)
    return ' | '.join(out)
if __name__=='__main__':
    jobs=[(p,kw) for kw in [dict(G=8,cffi=1.0),dict(G=2,cffi=0.5)] for p in ['uncontrolled','persistent_sync','persistent_selective','transient_selective']]
    with Pool(8) as p:
        for r in p.imap(job,jobs): print(r,flush=True)
