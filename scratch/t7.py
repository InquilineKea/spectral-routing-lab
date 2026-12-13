import sys,time;sys.path.insert(0,'.')
import numpy as np
from multiprocessing import Pool
from lab.data import Brain,NETS
from lab.model import Net
from lab.tasks import *
b=Brain()
def job(a):
    pol,kw=a; kw=dict(kw); amp=kw.pop('amp',1.0); ck=kw.pop('ck',{})
    base=dict(P=1.3,wS0=1.0,wS1=4.5,sigma=0.06,tauE=4.5,tauI=4.5,dt=0.5); base.update(kw)
    net=Net(b,**base).calibrate()
    drive=stream_drive(b,amp); rng=np.random.default_rng(0); B=512
    tr=make_trials(B,rng); ew=[(t,t+100) for t in [300,500,700,900,1100,1300]]
    r=run_trials(net,tr,pol,drive,seed=1,extra_windows=ew,**ck)
    out=['%-22s %s %s'%(pol,kw,ck)]
    out.append('   meanE over time: vis '+' '.join('%.2f'%r['wE'][i][:,b.net==0].mean() for i in range(1,7))+' | assoc '+' '.join('%.2f'%r['wE'][i][:,b.hier>0.6].mean() for i in range(1,7))+' | mot '+' '.join('%.2f'%r['wE'][i][:,b.net==1].mean() for i in range(1,7)))
    h=B//2
    for nm in ['Vis','Cont','Default','SomMot']:
        X=r['wE'][0][:,b.idx(nm)]; m=ridge_fit(X[:h],tr['target'][:h],lam=10); p=ridge_pred(m,X[h:])
        nd=~tr['dist'][h:]
        s=' tgt r %.2f (nodist %.2f, dist %.2f) acc %.2f | uncued r %.2f | distr r %.2f'%(corr(p,tr['target'][h:]),corr(p[nd],tr['target'][h:][nd]),corr(p[~nd],tr['target'][h:][~nd]),(np.sign(p)==np.sign(tr['target'][h:])).mean(),corr(p,tr['uncued'][h:]),corr(p[~nd],tr['dcued'][h:][~nd]))
        out.append('   %8s:'%nm+s)
    return '\n'.join(out)
if __name__=='__main__':
    jobs=[(p,kw) for kw in [dict(G=8,cffi=1.0),dict(G=3,cffi=0.7)] for p in ['uncontrolled','persistent_sync','persistent_selective','transient_selective']]
    if len(sys.argv)>1: jobs=eval(sys.argv[1])
    with Pool(8) as p:
        for r in p.imap(job,jobs): print(r,flush=True)
