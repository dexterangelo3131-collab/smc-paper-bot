from lib import *
import sys
T=pd.read_parquet("trades.parquet"); T=T[T.t>="2004-01-01"]
P={"train":("2004","2015"),"valid":("2015","2021")}
for grp,sy in (("FX",FX),("GOLD",["XAUUSD"])):
    X=T[T.sym.isin(sy)]; rows=[]
    for (nm,f,k),t in X.groupby(["name","filt","k"]):
        r=dict(name=nm,f=f,k=k)
        for p,(a,b) in P.items():
            q=t[(t.t>=a)&(t.t<b)]; lo,hi=ci(q); r|={p+"_n":len(q),p+"_win":(q.g>0).mean(),p+"_gross":q.g.mean(),p+"_net":q.n.mean(),p+"_lo":lo,p+"_hi":hi}
        rows.append(r)
    R=pd.DataFrame(rows).sort_values("train_net",ascending=False); R.to_csv(f"dev_{grp}.csv",index=False)
    print(grp,len(R),"cells; train net>0:",(R.train_net>0).sum()," train CI>0:",(R.train_lo>0).sum()," both net>0:",((R.train_net>0)&(R.valid_net>0)).sum())
    print(R.head(25).round(3).to_string(index=False))
