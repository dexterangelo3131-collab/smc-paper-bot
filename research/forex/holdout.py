from lib import *; import gotobi
T=pd.read_parquet("trades.parquet"); T=T[T.t>="2021"]
def line(l,t):
    lo,hi=ci(t); y=t.groupby(t.t.dt.year).n.agg(["mean","size"]).round(2); print(f"{l:44s} n={len(t)} win={(t.n>0).mean():.3f} gross={t.g.mean():+.3f} net={t.n.mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] L{t.n[t.dir>0].mean():+.2f}/S{t.n[t.dir<0].mean():+.2f}",dict(zip(y.index,zip(y['mean'],y['size']))))
s=lambda n,f,k,sy:T[(T.name==n)&(T.filt==f)&(T.k==k)&T.sym.isin(sy)]
G=["XAUUSD"]
for n,f in (("asia_breakout_farstop","with"),("asia_breakout_farstop","all"),("h4_ema20_pullback","all"),("nr7_inside_breakout","all"),("prevday_breakout","all")): line("GOLD "+n+"/"+f,s(n,f,3,G))
line("GOLD asia_breakout_farstop/with 2R",s("asia_breakout_farstop","with",2,G))
for n in ("h4_ema20_pullback","d1_band_reversal"): line("FX "+n,s(n,"all",3,FX))
q=gotobi.trades(ks=(3,),stops=(.25,)); q=q[q.t>="2021"]
line("GOTOBI stop .25 3R",q[q.k==3]); t=q[q.k==99]; line("GOTOBI time exit",t); print("bp/trade",(t.n*t.sdp).mean()*1e4)
o=gotobi.trades(ks=(3,),stops=(.25,),other=True); o=o[o.t>="2021"]; line("  non-gotobi days",o[o.k==3])
fx=T[T.sym.isin(FX)].groupby(["name","filt","k"]).n.mean(); print("FX cells net>0 in 2021+:",(fx>0).sum(),"of",len(fx),"best",fx.nlargest(5).round(3).to_dict())
