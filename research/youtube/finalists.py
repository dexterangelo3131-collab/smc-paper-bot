"""Every setup that passed the written bar on the first 5 coins, on 7 coins never used to pick it (1:3, before fees)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd,strats as s,study as z,specs
from multiprocessing import Pool
from strats import H,D
FRESH=["LINKUSDT","DOGEUSDT","ADAUSDT","LTCUSDT","AVAXUSDT","DOTUSDT","NEARUSDT"]
r=pd.read_csv("results.csv"); r=r[(r.rr==3)&(r.R>=.195)&(r.lo>0)&(r.R1>0)&(r.R2>0)&(r.coins>=4)&(r.elo>-.015)]
PASS={(a,b,c) for a,b,c in zip(r.strat,r.tf,r.trend)}
def one(sy):
    a=s.load(sy); t,o,h,l,c=[np.ascontiguousarray(a[:,i]) for i in range(5)]
    b4=s.bars(a,4*H); bd=s.bars(s.load("BTCUSDT"),D); be=bd.c<s.sma(bd.c,200); j=np.searchsorted(bd.ct,b4.ct,side="right")-1
    st=z.state(b4.h,b4.l,b4.c,s.atr(b4,20),np.where(j>=0,be[np.maximum(j,0)],False),120,3.); out=[]
    for n,tf,fn in specs.specs(a):
        for f in(0,1):
            if (n,tf,f) not in PASS: continue
            g=fn()
            if f: g=g[st[np.maximum(np.searchsorted(b4.ct,g[:,0],side="right")-1,0)]==g[:,1]]
            d=pd.DataFrame(s.sim(t,o,h,l,c,g,3.,500*specs.TF[tf]),columns=["t","side","R","risk","E","tx"]); d["k"]=f"{n} {tf}"+(" +4h trend" if f else ""); d["sym"]=sy; d["lim"]=bool(len(g)) and not np.isnan(g[0,3]); out.append(d)
    return pd.concat(out)
if __name__=="__main__":
    with Pool(4) as p: x=pd.concat(p.map(one,FRESH,chunksize=1))
    x["fee"]=np.where(x.lim,.0002+np.where(x.R>0,.0002,.0005),.001)/x.risk
    for k,d in x.groupby("k"):
        lo,hi,_=z.boot(d,d.R.values); m=pd.to_datetime(d.t,unit="ms"); print(f"{k:48s} n={len(d):5d} win={100*(d.R>0).mean():.0f}% R={d.R.mean():+.2f} [{lo:+.2f},{hi:+.2f}] fee={d.fee.mean():.2f} 20-23 {d[m<'2024'].R.mean():+.2f} 24-26 {d[m>='2024'].R.mean():+.2f} coins {(d.groupby('sym').R.mean()>0).sum()}/7")
