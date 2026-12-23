# AFTER the holdout was opened: description and robustness of the one survivor, no more selection
from lib import *; from sig import *
d=load("XAUUSD"); S=signals(d,*prep(d)); ei,di,sd,_=S[("asia_breakout_farstop","all")]
def r(k=3,hold=24,mult=1): 
    dd=d.copy(); dd["cost"]*=mult; t=run(dd,ei,di,sd,k,hold); return t[t.t>="2004"]
t=r(); 
for a,b in (("2004","2021"),("2021","2027"),("2004","2027")):
    q=t[(t.t>=a)&(t.t<b)]; e=q.n.cumsum(); dd=(e-e.cummax()).min(); L=(q.n<=0).astype(int); st=L.groupby((L==0).cumsum()).sum().max()
    yrs=(q.t.iloc[-1]-q.t.iloc[0]).days/365.25
    print(a,b,"n",len(q),"/yr %.0f"%(len(q)/yrs),"hit3R %.3f stop %.3f timeexit %.3f"%((q.g>2.99).mean(),(q.g<=-.99).mean(),((q.g>-.99)&(q.g<2.99)).mean()),"net %.3f CI %.3f %.3f"%(q.n.mean(),*ci(q)),"R/yr %.1f maxDD %.1fR losestreak %d"%(q.n.sum()/yrs,dd,st), "months green %.2f"%(q.groupby(q.t.dt.tz_localize(None).dt.to_period('M')).n.sum()>0).mean())
y=t.groupby(t.t.dt.year).n.sum(); print("years green",(y>0).sum(),"of",len(y),y.round(1).to_dict())
for k in (1.5,2,3,4):
    for h in (12,24,48): 
        q=r(k,h); print(f"target {k}R hold {h}h: dev {q[q.t<'2021'].n.mean():+.3f} 2021+ {q[q.t>='2021'].n.mean():+.3f}",end=" ; ")
    print()
for m in (2,3): q=r(mult=m); print(f"cost x{m}: dev {q[q.t<'2021'].n.mean():+.3f} 2021+ {q[q.t>='2021'].n.mean():+.3f}")
