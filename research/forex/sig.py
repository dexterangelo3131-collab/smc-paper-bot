import numpy as np, pandas as pd
from lib import *
def prep(d):
    D1=agg(d,"day"); D1=D1[D1.n>=12].copy()
    D1["sma50"]=D1.c.rolling(50).mean(); D1["sma200"]=D1.c.rolling(200).mean()
    D1["tr"]=np.sign(D1.c-D1.sma50)
    W=agg(d,d.day.dt.to_period("W").dt.start_time.values)
    h4=d.day+pd.to_timedelta(((d.nyh+7)%24)//4*4,unit="h"); H4=agg(d,h4.values)
    # previous completed day info on hourly bars
    P=D1[["h","l","c","atr","tr"]].shift(); 
    m=P.reindex(d.day.values); 
    for c in P: d["p"+c]=m[c].values
    ws=d.day.dt.to_period("W").dt.start_time.values; pw=W[["h","l"]].shift().reindex(ws); d["pwh"]=pw.h.values; d["pwl"]=pw.l.values
    return D1,W,H4
def nextentry(d,last):
    """first bar after a daily/4h close, but never the 17:00 or 18:00 NY rollover hours"""
    ny=d.nyh.values; n=len(d); r=np.asarray(last)+1
    for _ in range(3):
        b=(r<n)&np.isin(ny[np.minimum(r,n-1)],(17,18)); r=np.where(b,r+1,r)
    return r
def signals(d,D1,W,H4):
    o,h,l,c=(d[x].values for x in "ohlc"); S={}; n=len(d); lh=d.loh.values
    ptr=d.ptr.values; pa=d.patr.values
    def add(name,ei,di,sd,hold,tr=None):
        ei=np.asarray(ei); di=np.asarray(di); sd=np.asarray(sd,float); ok=(ei<n)&(di!=0)&np.isfinite(sd)&(sd>0)
        ei,di,sd=ei[ok],di[ok],sd[ok]; t=ptr[ei] if tr is None else np.asarray(tr)[ok]
        for f,mk in (("all",np.ones(len(ei),bool)),("with",t==di),("against",t==-di)): S[(name,f)]=(ei[mk],di[mk],sd[mk],hold)
    # Asian range
    a=d[d.loh<7].groupby("lod").agg(hi=("h","max"),lo=("l","min"),k=("h","size")); a=a[a.k>=6].reindex(d.lod.values)
    hi,lo=a.hi.values,a.lo.values; lod=d.lod.values
    def first(mask):  # first true per London day
        ix=np.flatnonzero(mask); _,u=np.unique(lod[ix],return_index=True); return ix[u]
    ses=(lh>=7)&(lh<=11)
    bo=np.where(c>hi,1,np.where(c<lo,-1,0))*ses; i=first(bo!=0); add("asia_breakout_farstop",i+1,bo[i],np.abs(c[i]-np.where(bo[i]>0,lo[i],hi[i])),24)
    add("asia_breakout_midstop",i+1,bo[i],np.abs(c[i]-(lo[i]+hi[i])/2),24)
    sw=np.where((l<lo)&(c>lo)&(c<hi),1,np.where((h>hi)&(c<hi)&(c>lo),-1,0))*ses; i=first(sw!=0)
    add("asia_sweep_reversal",i+1,sw[i],np.where(sw[i]>0,c[i]-l[i],h[i]-c[i])+.02*pa[i],24)
    day=d.day.values
    ph,pl=d.ph.values,d.pl.values; s2=(lh>=7)&(lh<=17)
    b=np.where((c>ph)&(o<=ph),1,np.where((c<pl)&(o>=pl),-1,0))*s2; i=first(b!=0); add("prevday_breakout",i+1,b[i],.5*pa[i],48)
    b=np.where((l<pl)&(c>pl),1,np.where((h>ph)&(c<ph),-1,0))*s2; i=first(b!=0); add("prevday_sweep",i+1,b[i],np.where(b[i]>0,c[i]-l[i],h[i]-c[i])+.05*pa[i],48)
    wh,wl=d.pwh.values,d.pwl.values
    b=np.where((l<wl)&(c>wl),1,np.where((h>wh)&(c<wh),-1,0))*s2; i=first(b!=0); add("prevweek_sweep_h1",i+1,b[i],np.where(b[i]>0,c[i]-l[i],h[i]-c[i])+.1*pa[i],120)
    # London-fix: move 07:00 -> 16:00 London
    op=d[d.loh==7].groupby("lod").o.first().reindex(d.lod.values).values; mv=(c-op)/pa
    i=np.flatnonzero((lh==15)&(np.abs(mv)>.7)); add("fix_fade",i+1,-np.sign(mv[i]).astype(int),.4*pa[i],16); add("fix_follow",i+1,np.sign(mv[i]).astype(int),.4*pa[i],24)
    i=np.flatnonzero((lh==11)&(np.abs(mv)>.4)); add("morning_follow",i+1,np.sign(mv[i]).astype(int),.35*pa[i],12); add("morning_fade",i+1,-np.sign(mv[i]).astype(int),.35*pa[i],12)
    # quiet-hours fade
    m=d.c.rolling(20).mean().values; sd=d.c.rolling(20).std().values; q=np.isin(d.nyh.values,(18,19,20,21,22))
    b=np.where(c>m+2*sd,-1,np.where(c<m-2*sd,1,0))*q; i=np.flatnonzero(b); add("night_band_fade",i+1,b[i],1.5*d.atrh.values[i],8)
    # daily
    E=nextentry(d,D1["last"].values); A=D1.atr.values; T=D1.tr.values; C=D1.c.values; H=D1.h.values; L=D1.l.values
    for N in (20,55):
        hh=D1.h.rolling(N).max().shift().values; ll=D1.l.rolling(N).min().shift().values
        add(f"d1_breakout{N}",E,np.where(C>hh,1,np.where(C<ll,-1,0)),2*A,24*30,T)
    pH,pL=D1.h.shift().values,D1.l.shift().values
    b=np.where((L<pL)&(C>pL)&(H<=pH),1,np.where((H>pH)&(C<pH)&(L>=pL),-1,0)); add("d1_crt",E,b,np.where(b>0,C-L,H-C)+.1*A,24*15,T)
    r=H-L; nr=(r<=pd.Series(r).rolling(7).min().values)|((H<pH)&(L>pL))
    lab=pd.Series(nr,index=D1.index).shift().reindex(d.day.values).fillna(False).values.astype(bool)
    b=np.where((c>ph),1,np.where(c<pl,-1,0))*s2*lab; i=first(b!=0); add("nr7_inside_breakout",i+1,b[i],.5*pa[i],72)
    ch=D1.c.diff(); up=ch.clip(lower=0).ewm(alpha=.5,adjust=False).mean(); dn=(-ch.clip(upper=0)).ewm(alpha=.5,adjust=False).mean(); rsi=(100*up/(up+dn)).values
    tl=np.sign(D1.c-D1.sma200).values; add("rsi2_extreme",E,np.where(rsi<10,1,np.where(rsi>90,-1,0)),1.5*A,24*10,tl)
    z=((D1.c-D1.c.rolling(20).mean())/D1.c.rolling(20).std()).values; pz=np.r_[np.nan,z[:-1]]
    add("d1_band_reversal",E,np.where((pz<-2)&(z>-2),1,np.where((pz>2)&(z<2),-1,0)),1.5*A,24*20,tl)
    we=np.r_[D1.index.to_period("W").values[1:]!=D1.index.to_period("W").values[:-1],False]; mom=np.sign(D1.c-D1.c.shift(60)).fillna(0).values.astype(int)
    add("weekly_momentum_12w",E,mom*we,2*A,24*30,tl)
    # 4h
    E4=nextentry(d,H4["last"].values); A4=H4.atr.values; C4=H4.c
    hh=H4.h.rolling(120).max().shift(); ll=H4.l.rolling(120).min().shift()
    e4=np.minimum(E4,n-1); t4=ptr[e4]
    add("h4_breakout120",E4,np.where(C4>hh,1,np.where(C4<ll,-1,0)),3*A4,24*20,t4)
    em=C4.ewm(span=20,adjust=False).mean(); x=np.where((C4>em)&(C4.shift()<em.shift()),1,np.where((C4<em)&(C4.shift()>em.shift()),-1,0)); add("h4_ema20_pullback",E4,x,1.5*A4,24*10,t4)
    ph4,pl4=H4.h.shift(),H4.l.shift(); b=np.where((H4.l<pl4)&(C4>pl4)&(H4.h<=ph4),1,np.where((H4.h>ph4)&(C4<ph4)&(H4.l>=pl4),-1,0)); add("h4_crt",E4,b,np.where(b>0,C4-H4.l,H4.h-C4)+.1*A4,24*5,t4)
    # weekend gap
    g=(d.o-d.c.shift())/d.patr; gap=(d.index.to_series().diff()>pd.Timedelta(hours=30)).values
    i=np.flatnonzero(gap&(np.abs(g.values)>.2)); add("weekend_gap_fade",i+3,-np.sign(g.values[i]).astype(int),.5*pa[i],48)
    return S
