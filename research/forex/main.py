import sys,pickle; from concurrent.futures import ProcessPoolExecutor
from sig import *
def one(s):
    d=load(s); S=signals(d,*prep(d)); R=[]
    for (nm,f),(ei,di,sd,hold) in S.items():
        for k in (2,3):
            t=run(d,ei,di,sd,k,hold)
            if t is not None and len(t): R.append(t.assign(sym=s,name=nm,filt=f,k=k))
    return pd.concat(R)
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: T=pd.concat(ex.map(one,FX+ME))
    T.to_parquet("trades.parquet"); print(len(T),T.t.min(),T.t.max())
