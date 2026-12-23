# DEV: long/short split and random-entry control for the gold survivors (same direction, hour, stop size in ATR, same trend state)
from lib import *
import sys
from sig import *
a0,a1=sys.argv[1:3]
d=load("XAUUSD"); S=signals(d,*prep(d)); pa=d.patr.values; tr=d.ptr.values; hr=d.loh.values; idx=np.arange(len(d)); yr=d.index.year.values
lim=(d.index>=a0)&(d.index<a1); rng=np.random.default_rng(1)
for nm,f in (("asia_breakout_farstop","with"),("asia_breakout_farstop","all"),("h4_ema20_pullback","all"),("nr7_inside_breakout","all"),("prevday_breakout","all")):
    ei,di,sd,hold=S[(nm,f)]; m=(ei<len(d)); ei,di,sd=ei[m],di[m],sd[m]; m=lim[ei]&np.isfinite(pa[ei]); ei,di,sd=ei[m],di[m],sd[m]; q=sd/pa[ei]
    t=run(d,ei,di,sd,3,hold); pools={}; C=[]
    for r in range(30):
        ne=np.empty(len(ei),int)
        for key in set(zip(hr[ei],tr[ei],yr[ei])):
            w=(hr[ei]==key[0])&(tr[ei]==key[1])&(yr[ei]==key[2])
            if key not in pools: pools[key]=idx[(hr==key[0])&(tr==key[1])&(yr==key[2])&lim&np.isfinite(pa)]
            ne[w]=rng.choice(pools[key],w.sum()) if len(pools[key]) else ei[w]
        x=run(d,ne,di,q*pa[ne],3,hold); C.append(x.n.mean())
    print(f"{nm}/{f}: net {t.n.mean():+.3f} long {t.n[t.dir>0].mean():+.3f} (n{(t.dir>0).sum()}) short {t.n[t.dir<0].mean():+.3f} (n{(t.dir<0).sum()}) | control {np.mean(C):+.3f} sd {np.std(C):.3f}  med stop {t.sdp.median()*1e4:.0f}bp hold {t.bars.median():.0f}h")
