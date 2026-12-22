"""The two survivors on 7 coins (plus EUR and gold) never used to pick them, and with stricter fills."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd,strats as s,study as z,specs as run
from multiprocessing import Pool
from strats import H,D,M
def one(sy):
    ld=s.load; a=ld(sy); t,o,h,l,c=[np.ascontiguousarray(a[:,i]) for i in range(5)]
    b4=s.bars(a,4*H); bd=s.bars(ld("BTCUSDT"),D); be=bd.c<s.sma(bd.c,200); j=np.searchsorted(bd.ct,b4.ct,side="right")-1
    st=z.state(b4.h,b4.l,b4.c,s.atr(b4,20),np.where(j>=0,be[np.maximum(j,0)],False),120,3.); at=lambda x:st[np.maximum(np.searchsorted(b4.ct,x,side="right")-1,0)]
    sg=s.sd_tradinglab(s.bars(a,15*M)); sg=sg[at(sg[:,0])==sg[:,1]]; sg4=s.st_ema200(b4); out=[]
    for v,g,hold,pen in(("SD",sg,500*15*M,0),("SD fill needs 0.03% deeper",sg,500*15*M,3e-4),("ST",sg4,500*240*M,0)):
        for R in(2.,3.):
            q=g.copy()
            if pen:   # must trade 0.03% through; still filled at the original (worse) limit price -> shift fill test, then re-price
                deep=q.copy(); deep[:,3]*=1-q[:,1]*pen; x=s.sim(t,o,h,l,c,deep,R,hold)   # filled deeper but pay the original level:
                E=x[:,4]/(1-x[:,1]*pen); S=x[:,4]*(1-x[:,1]*x[:,3]); rk=abs(E-S); xp=x[:,4]+x[:,1]*x[:,2]*x[:,3]*x[:,4]; x[:,2]=(xp-E)*x[:,1]/rk
            else: x=s.sim(t,o,h,l,c,q,R,hold)
            d=pd.DataFrame(x,columns=["t","side","R","risk","E","tx"]); d["v"]=v; d["rr"]=R; d["sym"]=sy; out.append(d)
    return pd.concat(out)
if __name__=="__main__":
    F=["LINKUSDT","DOGEUSDT","ADAUSDT","LTCUSDT","AVAXUSDT","DOTUSDT","NEARUSDT","EURUSDT","PAXGUSDT"]
    with Pool(4) as p: x=pd.concat(p.map(one,run.SY+F,chunksize=1))
    x["ts"]=pd.to_datetime(x.t,unit="ms"); x["grp"]=np.where(x.sym.isin(run.SY),"original 5",np.where(x.sym.isin(["EURUSDT","PAXGUSDT"]),"EUR+gold","7 fresh coins"))
    for (v,g,rr),d in x.groupby(["v","grp","rr"]):
        lo,hi,_=z.boot(d,d.R.values); fee=((.0002+np.where(d.R>0,.0002,.0005)) if v!="ST" else .001)/d.risk
        print(f"{v:28s}{g:14s}1:{rr:.0f} n={len(d):5d} win={100*(d.R>0).mean():.0f}% R={d.R.mean():+.2f} [{lo:+.2f},{hi:+.2f}] fee={fee.mean():.2f} 20-23 {d[d.ts<'2024'].R.mean():+.2f} 24-26 {d[d.ts>='2024'].R.mean():+.2f}")
    print(x[x.rr==3].pivot_table(index="sym",columns="v",values="R",aggfunc=["mean","count"]).round(2))
