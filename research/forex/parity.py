# live detector vs research signals on real Dukascopy hours, 2024-2026
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))
from sig import *; from smc_bot.gold_london import find
d=load("XAUUSD"); ei,di,sd,_=signals(d,*prep(d))[("asia_breakout_farstop","all")]
R={d.index[i]:(x,round(s,3)) for i,x,s in zip(ei,di,sd)}
x=d[d.index>="2024"].rename(columns=dict(o="open",h="high",l="low",c="close"))[["open","high","low","close"]]; L={}
for _,g in x.groupby(x.index.tz_convert("Europe/London").normalize()):
    s=find(g)
    if s: L[s["time"]]=(s["direction"],round(s["dist"],3))
R={k:v for k,v in R.items() if k>=x.index[0]}; print("live",len(L),"research",len(R),"identical",sum(R.get(k)==v for k,v in L.items()))
