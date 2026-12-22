"""All strategies, with and without the 4h trend, against random entries (same coin, side, stop size, target)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from multiprocessing import Pool
import strats as s, specs as run
from strats import H,D,M
from numba import njit
@njit
def state(h,l,c,a,bear,N,K):
    n=len(c); st=np.zeros(n); pos=0; stop=ext=0.
    for i in range(N+20,n):
        if pos:
            ext=max(ext,c[i]) if pos==1 else min(ext,c[i]); stop=max(stop,ext-K*a[i]) if pos==1 else min(stop,ext+K*a[i])
            if (pos==1 and c[i]<stop) or (pos==-1 and c[i]>stop): pos=0
        if pos==0:
            if c[i]>h[i-N:i].max(): pos=1; ext=c[i]; stop=c[i]-K*a[i]
            elif c[i]<l[i-N:i].min() and bear[i]: pos=-1; ext=c[i]; stop=c[i]+K*a[i]
        st[i]=pos
    return st
def one(sy):
    ld=s.load; a=ld(sy); t,o,h,l,c=[np.ascontiguousarray(a[:,i]) for i in range(5)]
    b4=s.bars(a,4*H); bd=s.bars(ld("BTCUSDT"),D); be=bd.c<s.sma(bd.c,200); j=np.searchsorted(bd.ct,b4.ct,side="right")-1
    st=state(b4.h,b4.l,b4.c,s.atr(b4,20),np.where(j>=0,be[np.maximum(j,0)],False),120,3.)
    at=lambda x:np.where((q:=np.searchsorted(b4.ct,x,side="right")-1)>=0,st[np.maximum(q,0)],0)
    hrs=np.arange((int(t[0])//H+1)*H,int(t[-1])-D,H); hs=at(hrs); rng=np.random.default_rng(3); rows=[]
    for n,tf,fn in run.specs(a):
        full=fn(); hold=500*run.TF[tf]
        for flt in(0,1):
            sig=full[at(full[:,0])==full[:,1]] if flt else full
            for R in(2.,3.):
                r=s.sim(t,o,h,l,c,sig,R,hold)
                if not len(r): continue
                d=pd.DataFrame(r,columns=["t","side","R","risk","E","tx"]); K=8; cs=np.full((len(r),K),np.nan)
                for k in range(K):
                    if flt:
                        e=np.zeros(len(r))
                        for sd in(1,-1):
                            p=np.flatnonzero(hs==sd); m=r[:,1]==sd
                            if not len(p) or not m.any(): continue
                            lo=np.searchsorted(hrs[p],r[m,0]-45*D); hi=np.maximum(np.searchsorted(hrs[p],r[m,0]+45*D),lo+1); e[m]=hrs[p[np.minimum((lo+rng.random(m.sum())*(hi-lo)).astype(int),len(p)-1)]]
                    else: e=hrs[rng.integers(0,len(hrs),len(r))]
                    ix=np.minimum(np.searchsorted(t,e),len(t)-2)
                    cs[:,k]=ctl(t,o,h,l,c,ix,r[:,1],r[:,3],R,hold)
                d["ctl"]=np.nanmean(cs,1); d["lim"]=len(sig)and ~np.isnan(sig[0,3]); d["strat"]=n; d["tf"]=tf; d["rr"]=R; d["flt"]=flt; d["sym"]=sy; rows.append(d)
    return pd.concat(rows)
@njit
def ctl(t,o,h,l,c,ix,sd,risk,R,hold):
    out=np.full(len(ix),np.nan); n=len(t)
    for k in range(len(ix)):
        j=ix[k]; E=o[j]; r=E*risk[k]; S=E-sd[k]*r; T=E+sd[k]*R*r; q=j; x=np.nan
        while q<n and t[q]<t[j]+hold:
            if (l[q]<=S if sd[k]==1 else h[q]>=S): x=-1.; break
            if (h[q]>=T if sd[k]==1 else l[q]<=T): x=R; break
            q+=1
        out[k]=x if x==x else (c[min(q,n-1)]-E)*sd[k]/r
    return out
def boot(d,v,B=2000,rng=np.random.default_rng(0)):
    w=(d.t.values//(7*D)).astype(int); u,i=np.unique(w,return_inverse=True); S=np.bincount(i,v); N=np.bincount(i); k=rng.integers(0,len(u),(B,len(u))); m=S[k].sum(1)/N[k].sum(1); return *np.percentile(m,[2.5,97.5]),(m<=0).mean()
if __name__=="__main__":
    with Pool(4) as p: x=pd.concat(p.map(one,run.SY,chunksize=1))
    x["ts"]=pd.to_datetime(x.t,unit="ms"); win=x.R>0; x["fee"]=np.where(x.lim,.0002+np.where(win,.0002,.0005),.001)/x.risk; x.to_parquet(f"{s.LAB}/trades.parquet"); A=[]
    for (n,tf,f,rr),d in x.groupby(["strat","tf","flt","rr"]):
        if len(d)<60: continue
        lo,hi,p=boot(d,d.R.values); dl,dh,dp=boot(d,(d.R-d.ctl).values); a=d[d.ts<"2024"]; b=d[d.ts>="2024"]
        A.append(dict(strat=n,tf=tf,trend=f,rr=rr,n=len(d),win=(d.R>0).mean()*100,R=d.R.mean(),lo=lo,hi=hi,p=p,R1=a.R.mean(),R2=b.R.mean(),ctl=d.ctl.mean(),edge=(d.R-d.ctl).mean(),elo=dl,ehi=dh,fee=d.fee.mean(),coins=int((d.groupby("sym").R.mean()>0).sum()),yrs=int((d.groupby(d.ts.dt.year).R.mean()>0).sum())))
    A=pd.DataFrame(A); A.to_csv("results.csv",index=False); pd.set_option("display.width",250,"display.max_rows",400,"display.max_columns",30)
    print(len(A)); q=A[(A.rr==3)]; ok=q[(q.R>=.15)&(q.lo>0)&(q.R1>0)&(q.R2>0)&(q.coins>=4)]; print(ok.sort_values("R",ascending=False).round(2).to_string(index=False))
    print(A[A.strat.str.contains("TradingLab|Asia sweep, t|ORB retest")].round(2).to_string(index=False))
