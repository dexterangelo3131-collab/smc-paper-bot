"""Change every setting of the two survivors, and send the alert late."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd
from multiprocessing import Pool
import strats as s, specs as run, study as z
from strats import H,D,M
sd,st_=s.sd_tradinglab,s.st_ema200
def one(sy):
    ld=s.load; a=ld(sy); t,o,h,l,c=[np.ascontiguousarray(a[:,i]) for i in range(5)]
    b4=s.bars(a,4*H); bd=s.bars(ld("BTCUSDT"),D); be=bd.c<s.sma(bd.c,200); j=np.searchsorted(bd.ct,b4.ct,side="right")-1
    st=z.state(b4.h,b4.l,b4.c,s.atr(b4,20),np.where(j>=0,be[np.maximum(j,0)],False),120,3.); at=lambda x:st[np.maximum(np.searchsorted(b4.ct,x,side="right")-1,0)]
    B={k:s.bars(a,k*M) for k in(10,15,20,30,60,120,240,360,480)}; out=[]
    def add(name,sig,flt,delay=0,hold=None,b=None):
        if flt: sig=sig[at(sig[:,0])==sig[:,1]]
        sig=sig.copy()
        if delay:                      # alert arrives late: drop setups already filled, order goes live at ts+delay
            i0=np.searchsorted(t,sig[:,0]); i1=np.searchsorted(t,sig[:,0]+delay); k=np.array([not((l[x:y].min()<q[3]) if q[1]==1 else (h[x:y].max()>q[3])) if y>x else True for x,y,q in zip(i0,i1,sig)],bool); sig=sig[k]; sig[:,0]+=delay
        for R in(2.,3.):
            r=s.sim(t,o,h,l,c,sig,R,500*15*M if hold is None else hold)
            d=pd.DataFrame(r,columns=["t","side","R","risk","E","tx"]); d["v"]=name; d["rr"]=R; d["sym"]=sy; out.append(d)
    f=B[15]; base=sd(f); add("SD base",base,1)
    for k,v in dict(k=(2,5),W=(25,60,100),mrr=(1.5,2.,3.),buf=(0.,.2),life=(50,200)).items():
        for x in v: add(f"SD {k}={x}",sd(f,**{k:x}),1)
    for m in(10,20,30): add(f"SD tf={m}m",sd(B[m]),1,hold=500*m*M)
    for dl in(1,2,4): add(f"SD alert {dl}h late",base,1,delay=dl*H)
    add("SD long only",base[base[:,1]==1],1); add("SD short only",base[base[:,1]==-1],1)
    add("SD against/no trend",base[at(base[:,0])!=base[:,1]],0)
    for m in(120,240,360,480): add(f"ST tf={m}m",st_(B[m]),0,hold=500*m*M)
    for k,v in dict(p=(6,10,14),m=(3.,3.5,4.5,5.),e=(100,300),a=(1.,2.,3.)).items():
        for x in v: add(f"ST {k}={x}",st_(B[240],**{k:x}),0,hold=500*240*M)
    return pd.concat(out)
if __name__=="__main__":
    with Pool(4) as p: x=pd.concat(p.map(one,run.SY,chunksize=1))
    x["ts"]=pd.to_datetime(x.t,unit="ms"); A=[]
    for (v,rr),d in x.groupby(["v","rr"],sort=False):
        lo,hi,_=z.boot(d,d.R.values); A.append(dict(v=v,rr=rr,n=len(d),win=100*(d.R>0).mean(),R=d.R.mean(),lo=lo,hi=hi,R1=d[d.ts<"2024"].R.mean(),R2=d[d.ts>="2024"].R.mean(),stop_pct=100*d.risk.median(),coins=(d.groupby("sym").R.mean()>0).sum(),**d.groupby(d.ts.dt.year).R.mean().round(2).rename(str).to_dict()))
    A=pd.DataFrame(A); print(A[A.rr==3].round(2).to_string(index=False)); print(A[(A.rr==2)&A.v.isin(["SD base","SD alert 1h late","ST tf=240m"])].round(2).to_string(index=False))
    for v in("SD base","ST tf=240m"):
        for rr in(2.,3.):
            d=x[(x.v==v)&(x.rr==rr)].sort_values("t"); L="".join("L" if r<=0 else "W" for r in d.R); print(v,rr,"n",len(d),"worst run",max(map(len,L.split("W"))),"per week",round(len(d)/364,1),"hold h",round(((d.tx-d.t)/H).median(),1), "bysym",d.groupby("sym").R.mean().round(2).to_dict())
