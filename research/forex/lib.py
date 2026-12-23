import numpy as np, pandas as pd, numba as nb
import os; D=os.environ.get("DUKA_DIR","duka_hourly")+"/"   # <SYM>_1h.csv.gz, Dukascopy hourly bid candles
FX=["EURUSD","GBPUSD","USDJPY","AUDUSD","NZDUSD","USDCAD","USDCHF"]; ME=["XAUUSD","XAGUSD"]
SC={s:1e5 for s in FX}; SC["USDJPY"]=1e3; SC["XAUUSD"]=1e3; SC["XAGUSD"]=1e3
PIP={s:1e-4 for s in FX}; PIP["USDJPY"]=1e-2
# all-in round trip cost: spread+commission+slippage, pips; metals in fraction of price
COST={"EURUSD":1.0,"GBPUSD":1.3,"USDJPY":1.2,"AUDUSD":1.2,"NZDUSD":1.6,"USDCAD":1.6,"USDCHF":1.5}
def load(s):
    d=pd.read_csv(D+s+"_1h.csv.gz",index_col=0); d.index=pd.to_datetime(d.index,utc=True)
    d=d[(d.v>0)]; d=d[~d.index.duplicated()].sort_index()
    d[["o","h","l","c"]]/=SC[s]
    ny=d.index.tz_convert("America/New_York"); lo=d.index.tz_convert("Europe/London")
    d["nyh"]=ny.hour; d["loh"]=lo.hour; d["lod"]=lo.tz_localize(None).normalize()
    day=(ny.tz_localize(None)+pd.Timedelta(hours=7)).normalize()   # 17:00 NY = new day
    d["day"]=day; d=d[d.day.dt.dayofweek<5]
    pc=d.c.shift(); tr=np.maximum(d.h,pc)-np.minimum(d.l,pc)
    d["atrh"]=tr.rolling(24*5).mean()
    d["cost"]=COST[s]*PIP[s] if s in FX else d.c*(1e-4 if s=="XAUUSD" else 8e-4)
    # rollover hour spreads are several times wider
    d.loc[d.nyh==17,"cost"]*=4
    return d
def agg(d,key):
    g=d.groupby(key,sort=True)
    x=pd.DataFrame({"o":g.o.first(),"h":g.h.max(),"l":g.l.min(),"c":g.c.last(),"n":g.o.size()})
    pos=pd.Series(np.arange(len(d)),index=d.index); x["last"]=pos.groupby(np.asarray(key if not isinstance(key,str) else d[key])).max()
    pc=x.c.shift(); x["atr"]=(np.maximum(x.h,pc)-np.minimum(x.l,pc)).rolling(20).mean()
    return x
@nb.njit(cache=True)
def sim(o,h,l,c,cost,ei,di,sd,k,hold):
    """enter at open of bar ei, stop first if both hit, no overlapping trades"""
    out=np.full(len(ei),np.nan); ex=np.full(len(ei),-1); g=np.full(len(ei),np.nan); busy=-1; n=len(o)
    for j in range(len(ei)):
        i=ei[j]
        if i<=busy or i>=n-1 or not sd[j]>0: continue
        e=o[i]; s=e-di[j]*sd[j]; t=e+di[j]*sd[j]*k[j]; r=np.nan; m=i
        for m in range(i,min(n,i+hold[j])):
            if di[j]>0:
                if l[m]<=s: r=(min(s,o[m]) if m>i else s)-e; break
                if h[m]>=t: r=t-e; break
            else:
                if h[m]>=s: r=e-(max(s,o[m]) if m>i else s); break
                if l[m]<=t: r=e-t; break
        if np.isnan(r): r=(c[m]-e)*di[j]
        busy=m; ex[j]=m; g[j]=r/sd[j]; out[j]=(r-cost[i])/sd[j]
    return g,out,ex
def run(d,ei,di,sd,k,hold):
    if len(ei)==0: return None
    a=np.argsort(ei,kind="stable"); ei=np.asarray(ei,np.int64)[a]; di=np.asarray(di,np.int64)[a]; sd=np.asarray(sd,float)[a]
    mn=1.0*d.cost.values[np.minimum(ei,len(d)-1)]*3   # stop at least 3x the cost
    sd=np.maximum(sd,mn)
    g,n,ex=sim(*(d[x].values for x in ("o","h","l","c","cost")),ei,di,sd,np.full(len(ei),float(k)),np.full(len(ei),int(hold)))
    ok=ex>=0
    return pd.DataFrame({"t":d.index[ei[ok]],"dir":di[ok],"g":g[ok],"n":n[ok],"bars":ex[ok]-ei[ok]+1,"sdp":sd[ok]/d.o.values[ei[ok]]})
def ci(t,col="n",B=1000,seed=0):
    if len(t)<20: return (np.nan,np.nan)
    w=t.t.dt.tz_localize(None).dt.to_period("W").astype(str); q=t.groupby(w)[col].agg(["sum","size"]).values
    r=np.random.default_rng(seed); ix=r.integers(0,len(q),(B,len(q))); s=q[ix].sum(1)
    return tuple(np.percentile(s[:,0]/s[:,1],[2.5,97.5]))
