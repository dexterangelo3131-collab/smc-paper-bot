# second batch, DEV ONLY (<2021): time-of-day, gotobi, month-end, currency strength, crosses mean reversion
from lib import *
from main import one
import itertools
A={s:load(s) for s in FX+["XAUUSD"]}
def stat(x,lab,ppy=None):
    x=x.dropna(); o=[]
    for a,b in (("2004","2015"),("2015","2021")):
        q=x[(x.index>=a)&(x.index<b)]; o+=[f"{q.mean()*1e4:+.2f}bp t={q.mean()/q.std()*len(q)**.5:+.1f} n={len(q)}"]
    print(f"{lab:44s}",*o,sep=" | ")
print("== fixed-window returns, NET of cost, bp per trade")
def win(d,h0,h1,tz="loh"):   # open of hour h0 to open of hour h1 same London day
    a=d[d[tz]==h0]; b=d[d[tz]==h1]; ka=a.lod if tz=="loh" else a.day; kb=b.lod if tz=="loh" else b.day
    x=pd.Series(a.o.values,index=ka.values); y=pd.Series(b.o.values,index=kb.values); c=pd.Series((a.cost/a.o).values,index=ka.values)
    return (np.log(y/x)).dropna(),c
for s in A:
    base_usd=s.startswith("USD")
    r,c=win(A[s],7,15); d=1 if base_usd else -1; stat(d*r-c.reindex(r.index),f"{s} foreign ccy short 07-15 London")
    r,c=win(A[s],16,21); stat(-d*r-c.reindex(r.index),f"{s} foreign ccy long 16-21 London")
    r,c=win(A[s],13,16); stat(d*r-c.reindex(r.index),f"{s} USD long into 4pm fix 13-16")
print("== gotobi USDJPY long 03:00->10:00 JST"); d=A["USDJPY"].copy(); jt=d.index.tz_convert("Asia/Tokyo"); d["jh"]=jt.hour; d["jd"]=jt.tz_localize(None).normalize()
a=d[d.jh==3].set_index("jd"); b=d[d.jh==10].set_index("jd"); r=(np.log(b.o/a.o)).dropna(); c=(a.cost/a.o).reindex(r.index)
bd=pd.Series(r.index,index=r.index); got=set()
for m in pd.date_range("2003-01-01","2026-12-01",freq="MS"):
    for q in (5,10,15,20,25,m.days_in_month):
        x=m+pd.Timedelta(days=q-1)
        while x.dayofweek>4: x-=pd.Timedelta(days=1)
        got.add(x)
g=r.index.isin(list(got)); stat((r-c)[g],"gotobi days net"); stat((r-c)[~g],"other days net"); stat(r[g],"gotobi gross")
print("== month-end last day 07->15 London reversal of month move skipped; currency strength long/short, weekly rebalance")
D={s:agg(A[s],"day").query("n>=12").c for s in FX}; P=pd.DataFrame(D).ffill().dropna()
F=np.log(P); 
for s in ("USDJPY","USDCAD","USDCHF"): F[s]=-F[s]
F["USD"]=0.
cst=pd.Series({s:COST[s]*PIP[s]/P[s].median() for s in FX}|{"USD":0.})
W=F.resample("W-FRI").last().dropna(); R=W.diff().shift(-1)
for lb,sgn,nn in itertools.product((1,4,12,26,52),(1,),(2,3)):
    m=(W-W.shift(lb))*sgn; rk=m.rank(axis=1); w=((rk>8-nn)*1.-(rk<=nn)*1.)/nn; w[m.isna().any(axis=1)]=0
    tc=(w.diff().abs()*cst/2).sum(axis=1); x=(w*R).sum(axis=1)-tc; x=x[w.abs().sum(axis=1)>0]; stat(x,f"strength mom lookback {lb}w top/bottom {nn} weekly")
print("== crosses z-score mean reversion (close only), cost 2.5bp round trip")
pairs=[("EURUSD","GBPUSD"),("AUDUSD","NZDUSD"),("EURUSD","USDCHF"),("AUDUSD","USDCAD"),("NZDUSD","USDCAD"),("GBPUSD","USDCHF"),("EURUSD","USDCAD"),("EURUSD","AUDUSD")]
for (a,b),n in itertools.product(pairs,(20,60)):
    x=np.log(P[a])-(-1 if b.startswith("USD") else 1)*np.log(P[b]); z=(x-x.rolling(n).mean())/x.rolling(n).std()
    pos=np.zeros(len(x)); p=0; zz=z.values
    for i in range(len(x)):
        if p==0 and abs(zz[i])>2: p=-np.sign(zz[i])
        elif p!=0 and p*zz[i]>0: p=0
        pos[i]=p
    pos=pd.Series(pos,index=x.index); y=pos.shift()*x.diff()-pos.diff().abs().shift()*1.25e-4; en=(pos!=0)&(pos.shift()==0); tid=en.cumsum().shift(); t=y.groupby(tid).sum(); t.index=x.index[en][:len(t)] if len(t)==en.sum() else [x.index[en][int(k)-1] if k>0 else x.index[0] for k in t.index]
    stat(t[t!=0],f"{a}/{b} z{n} revert")
