"""Rules re-implemented from the videos / Freqtrade repo. Every function returns rows
(sig_ms, side, stop, limit|nan, expiry_ms). sig_ms = close time of the signal candle; nothing uses later data."""
import os
import numpy as np, pandas as pd
from numba import njit
H=3_600_000; M=60_000; D=24*H
class B: pass
LAB=os.environ.get("YT_LAB","yt_lab")   # candles and results go here, outside git
load=lambda sym: np.load(f"{LAB}/raw/{sym}.npy")
def bars(a,tf_ms,off=0):
    k=(a[:,0].astype(np.int64)-off)//tf_ms; s=np.r_[0,np.flatnonzero(np.diff(k))+1]; e=np.r_[s[1:],len(k)]-1
    b=B(); b.t=k[s]*tf_ms+off; b.ct=b.t+tf_ms; b.o=a[s,1]; b.h=np.maximum.reduceat(a[:,2],s); b.l=np.minimum.reduceat(a[:,3],s)
    b.c=a[e,4]; b.v=np.add.reduceat(a[:,5],s); b.tf=tf_ms; b.n=len(s)
    if b.ct[-1]>a[-1,0]+M:                       # drop the unfinished last bar
        for x in("t","ct","o","h","l","c","v"): setattr(b,x,getattr(b,x)[:-1])
        b.n-=1
    return b
S_=pd.Series
def ema(x,n): return S_(x).ewm(span=n,adjust=False,min_periods=n).mean().values
def sma(x,n): return S_(x).rolling(n).mean().values
def rma(x,n): return S_(x).ewm(alpha=1/n,adjust=False,min_periods=n).mean().values
def sh(x,k=1): r=np.full(len(x),np.nan); r[k:]=x[:-k]; return r
def rmax(x,n): return S_(x).rolling(n).max().values
def rmin(x,n): return S_(x).rolling(n).min().values
def atr(b,n=14):
    pc=sh(b.c); tr=np.nanmax(np.c_[b.h-b.l,abs(b.h-pc),abs(b.l-pc)],1); return rma(tr,n)
def rsi(x,n=14):
    d=np.diff(x,prepend=x[0]); u=rma(np.maximum(d,0),n); w=rma(np.maximum(-d,0),n); return 100-100/(1+u/np.where(w==0,1e-12,w))
def adx(b,n=14):
    up=b.h-sh(b.h); dn=sh(b.l)-b.l; a=atr(b,n)
    p=100*rma(np.nan_to_num(np.where((up>dn)&(up>0),up,0)),n)/a; m=100*rma(np.nan_to_num(np.where((dn>up)&(dn>0),dn,0)),n)/a
    return rma(np.nan_to_num(100*abs(p-m)/np.where(p+m==0,1,p+m)),n)
@njit
def _st(h,l,c,a,m):
    n=len(c); d=np.zeros(n); line=np.full(n,np.nan); up=dn=np.nan; cur=1.
    for i in range(1,n):
        if a[i]!=a[i]: continue
        mid=(h[i]+l[i])/2; u=mid+m*a[i]; w=mid-m*a[i]
        if up!=up: up,dn=u,w
        else:
            if u<up or c[i-1]>up: up=u
            if w>dn or c[i-1]<dn: dn=w
        if cur==1 and c[i]<dn: cur=-1.
        elif cur==-1 and c[i]>up: cur=1.
        d[i]=cur; line[i]=dn if cur==1 else up
    return d,line
def supertrend(b,p,m): return _st(b.h,b.l,b.c,atr(b,p),m)
def out(b,i,side,stop,limit=None,life=None):
    i=np.asarray(i,int); r=np.full((len(i),5),np.nan); r[:,0]=b.ct[i]; r[:,1]=side; r[:,2]=stop
    if limit is not None: r[:,3]=limit; r[:,4]=b.ct[i]+life
    return r
def two(b,L,S,dist):
    """market entries both ways, stop = close -/+ dist"""
    i=np.flatnonzero(L); j=np.flatnonzero(S); r=np.r_[out(b,i,1,b.c[i]-dist[i]),out(b,j,-1,b.c[j]+dist[j])]
    return r[np.argsort(r[:,0],kind="stable")]
def cross(x,y): return (x>y)&(sh(x)<=sh(y))
# ---------- indicator strategies
def ema_rsi_engulf(b):                     # TradingLab scalping
    e=ema(b.c,200); r=rsi(b.c); po,pc=sh(b.o),sh(b.c)
    L=(pc<po)&(b.c>b.o)&(b.o<=pc)&(b.c>po)&(b.c>e)&(r>50); S=(pc>po)&(b.c<b.o)&(b.o>=pc)&(b.c<po)&(b.c<e)&(r<50)
    return two(b,L,S,2*(b.h-b.l))
def dema_st(b):                            # TradingLab DEMA200 + Supertrend(12,3)
    e1=S_(b.c).ewm(span=200,adjust=False).mean(); d=(2*e1-e1.ewm(span=200,adjust=False).mean()).values.copy(); d[:400]=np.nan
    s,line=supertrend(b,12,3); f=s!=sh(s); x=abs(b.c-line); return two(b,f&(s==1)&(b.c>d),f&(s==-1)&(b.c<d),x)
def st_ema200(b,p=8,m=4.,e=200,a=1.5):      # Quant Tactics supertrend(8,4)
    e=ema(b.c,e); s,_=supertrend(b,p,m); f=s!=sh(s); return two(b,f&(s==1)&(b.c>e),f&(s==-1)&(b.c<e),a*atr(b))
def bb_squeeze(b):                         # Quant Tactics squeeze
    m=sma(b.c,20); sd=S_(b.c).rolling(20).std(ddof=0).values; w=4*sd/m
    q=S_(w).rolling(50).quantile(.25).values; sq=S_((w<=q).astype(float)).rolling(15).max().values>0
    roc=b.c/sh(b.c,10)-1; e=ema(b.c,200); up=b.c>m+2*sd; dn=b.c<m-2*sd
    L=up&sq&(roc>.04)&(b.c>e); S=dn&sq&(roc<-.04)&(b.c<e); L&=~(np.r_[False,L[:-1]]); S&=~(np.r_[False,S[:-1]]); return two(b,L,S,2*atr(b))
def asof(b,hb,x):
    j=np.searchsorted(hb.ct,b.ct,side="right")-1; r=np.where(j>=0,x[np.maximum(j,0)],np.nan); return r
def mr_bb(b,b4):                           # Quant Tactics mean reversion
    m=sma(b.c,20); sd=S_(b.c).rolling(20).std(ddof=0).values; r4=asof(b,b4,rsi(b4.c)); a4=asof(b,b4,adx(b4)); a1=adx(b); ok=(a1>20)&(a4>25); A=atr(b)
    L=(b.c<m-2*sd)&(r4>55)&ok; S=(b.c>m+2*sd)&(r4<45)&ok; return two(b,L,S,4.5*A)
def ema_cross_level(b):                    # Trading Data 9/20 at a twice-tested level
    f=ema(b.c,9); s=ema(b.c,20); A=atr(b); up=cross(f,s); dn=cross(s,f); return _lvl(b,up,dn,A)
def _lvl(b,up,dn,A):
    P=piv(b.h,b.l,3); r=_lvlk(b.h,b.l,b.c,A,up,dn,P[0],P[1]); 
    return out(b,r[:,0],r[:,1],r[:,2]) if len(r) else np.zeros((0,5))
@njit
def piv(h,l,k):
    n=len(h); H_=np.zeros(n,np.bool_); L_=np.zeros(n,np.bool_)
    for i in range(k,n-k):
        a=b=True
        for q in range(i-k,i+k+1):
            if q==i: continue
            if h[q]>=h[i]: a=False
            if l[q]<=l[i]: b=False
        H_[i]=a; L_[i]=b
    return H_,L_
@njit
def _lvlk(h,l,c,A,up,dn,PH,PL):
    out=[]; n=len(c)
    for i in range(200,n):
        if not(up[i] or dn[i]) or A[i]!=A[i]: continue
        sd=1 if up[i] else -1; tol=.5*A[i]; ext=l[i-5:i+1].min() if sd==1 else h[i-5:i+1].max(); t=0; far=ext
        for j in range(i-150,i-8):            # earlier swing touches of the same zone (either side = flip zone)
            for p,x in((PL[j],l[j]),(PH[j],h[j])):
                if p and abs(x-ext)<=tol: t+=1; far=min(far,x) if sd==1 else max(far,x)
        if t>=2:
            st=far-.1*A[i] if sd==1 else far+.1*A[i]
            out.append((float(i),float(sd),st))
    return np.array(out).reshape(-1,3)
# ---------- structure strategies
@njit
def _bnr(o,h,l,c,A,PH,PL,k):                # break & retest of a level with >=2 touches, rejection close
    out=[]; n=len(c)
    for sd in(1,-1):
        lv=np.nan; bi=-1
        for i in range(120,n):
            if A[i]!=A[i]: continue
            if bi>=0:
                if i-bi>30 or (c[i]-lv)*sd<-.5*A[i]: bi=-1
                elif i-bi>=2 and ((sd==1 and l[i]<=lv+.15*A[i] and c[i]>lv and c[i]>o[i] and c[i]>h[i-1]) or (sd==-1 and h[i]>=lv-.15*A[i] and c[i]<lv and c[i]<o[i] and c[i]<l[i-1])):
                    x=l[i-2:i+1].min() if sd==1 else h[i-2:i+1].max(); out.append((float(i),float(sd),x-sd*.1*A[i])); bi=-1
            else:
                x=np.nan; t=0
                for j in range(i-k,i-100,-1):       # most recent swing just broken
                    if (PH[j] if sd==1 else PL[j]):
                        y=h[j] if sd==1 else l[j]
                        if (c[i]-y)*sd>0 and (c[i-1]-y)*sd<=0:
                            t=0
                            for q in range(i-100,i-k+1):
                                if (PH[q] and abs(h[q]-y)<.4*A[i]) or (PL[q] and abs(l[q]-y)<.4*A[i]): t+=1
                            if t>=2: x=y; break
                if x==x: lv=x; bi=i
    return np.array(out).reshape(-1,3)
def srt(r): return r[np.argsort(r[:,0],kind="stable")] if len(r) else np.zeros((0,3))
def break_retest(b):
    P=piv(b.h,b.l,3); r=srt(_bnr(b.o,b.h,b.l,b.c,atr(b),P[0],P[1],3)); return out(b,r[:,0],r[:,1],r[:,2])
@njit
def _sd_lab(o,h,l,c,A,PH,PL,k,W,mrr,buf):            # TradingLab: valid-low structure, base candle before impulse, limit, needs >=mrrR to last extreme
    out=[]; n=len(c); tr=0; vh=np.nan; vl=np.nan; lsh=lsl=np.nan
    for i in range(k+W+20,n):
        j=i-k
        if PH[j]: lsh=h[j]
        if PL[j]: lsl=l[j]
        nb=0
        if tr>=0 and lsh==lsh and c[i]>lsh and lsl==lsl: tr=1; vl=lsl; nb=1; brk=lsh; lsh=np.nan
        elif tr<=0 and lsl==lsl and c[i]<lsl and lsh==lsh: tr=-1; vh=lsh; nb=-1; brk=lsl; lsl=np.nan
        elif tr==1 and vl==vl and c[i]<vl: tr=-1; vh=h[i-20:i+1].max(); nb=-1
        elif tr==-1 and vh==vh and c[i]>vh: tr=1; vl=l[i-20:i+1].min(); nb=1
        if nb!=0 and A[i]==A[i]:
            # origin of the impulse: last opposite candle before the extreme of the last W bars
            w=i-W+(np.argmin(l[i-W:i+1]) if nb==1 else np.argmax(h[i-W:i+1])); z=w
            while z>w-6 and (c[z]-o[z])*nb>0: z-=1
            hi=h[z]; lo=l[z]; e=hi if nb==1 else lo; s=(lo if nb==1 else hi)-nb*buf*A[i]
            ext=h[w:i+1].max() if nb==1 else l[w:i+1].min()
            if (e-s)*nb>0 and (ext-e)*nb/((e-s)*nb)>=mrr and (c[i]-e)*nb>0: out.append((float(i),float(nb),s,e))
    return np.array(out).reshape(-1,4)
def sd_tradinglab(b,k=3,W=40,mrr=2.5,buf=.05,life=100):
    P=piv(b.h,b.l,k); r=srt(_sd_lab(b.o,b.h,b.l,b.c,atr(b),P[0],P[1],k,W,mrr,buf)); return out(b,r[:,0],r[:,1],r[:,2],r[:,3],life*b.tf)
@njit
def _sd_pat(o,h,l,c,A,E):                  # Trade with Pat: 3+ strong candles with FVG, fresh zone, first touch closes in/above, first reaction candle
    out=[]; n=len(c)
    for sd in(1,-1):
        zs=[(0.,0.,0.,0)]; zs.clear()
        for i in range(210,n):
            if A[i]!=A[i] or E[i]!=E[i]: continue
            keep=[(0.,0.,0.,0)]; keep.clear()
            for top,bot,wick,st in zs:        # st 0 = fresh, 1 = touched & waiting for reaction
                if (c[i]-bot)*sd<0: continue
                t=(l[i]<=top) if sd==1 else (h[i]>=top)
                if st==0 and t: st=1
                if st>=1:
                    if (c[i]-o[i])*sd>0 and (c[i]-E[i])*sd>0:
                        x=min(wick,l[i]) if sd==1 else max(wick,h[i]); out.append((float(i),float(sd),x-sd*.05*A[i])); continue
                    st+=1
                    if st>6: continue
                keep.append((top,bot,wick,st))
            zs=keep[-8:]
            g=True
            for q in range(i-2,i+1):
                if (c[q]-o[q])*sd<=0: g=False
            if g and (c[i-3]-o[i-3])*sd<=0 and (c[i]-o[i-2])*sd>1.5*A[i]:
                fvg=(l[i]>h[i-2]) if sd==1 else (h[i]<l[i-2])
                if fvg:
                    z=i-3; top=max(o[z],c[z]) if sd==1 else min(o[z],c[z]); bot=min(o[z],c[z]) if sd==1 else max(o[z],c[z])
                    zs.append((top,bot,min(l[z],l[i-2]) if sd==1 else max(h[z],h[i-2]),0))
    return np.array(out).reshape(-1,3)
def sd_pat(b): r=srt(_sd_pat(b.o,b.h,b.l,b.c,atr(b),ema(b.c,200))); return out(b,r[:,0],r[:,1],r[:,2])
# ---------- session strategies on 5m bars; local clock from tz database
def local(b,tz):
    t=pd.DatetimeIndex(pd.to_datetime(b.t,unit="ms",utc=True)).tz_convert(tz); return (t.hour*60+t.minute).values, t.normalize().tz_localize(None).values.astype("datetime64[D]").astype(int), t.dayofweek.values
def dayloop(b,tz):
    m,d,w=local(b,tz); s=np.r_[0,np.flatnonzero(np.diff(d))+1]; e=np.r_[s[1:],len(d)]; return m,w,s,e
@njit
def _asia(o,h,l,c,A,m,s,e,maxatr):
    out=[]
    for q in range(len(s)):
        a,z=s[q],e[q]; hi=-1e18; lo=1e18; swh=swl=False; ext=np.nan; sd=0; ch=False; lv=np.nan; pb=False; aa=np.nan
        for i in range(a,z):
            if m[i]<300: hi=max(hi,h[i]); lo=min(lo,l[i]); aa=A[i]; continue
            if hi<lo or m[i]>=660: break
            R=hi-lo
            if maxatr>0 and R>maxatr*aa: break
            if h[i]>hi and not swh: swh=True
            if l[i]<lo and not swl: swl=True
            if swh and swl: break
            if not(swh or swl): continue
            nsd=-1 if swh else 1
            if sd==0: sd=nsd; ext=h[i] if sd==-1 else l[i]; ch=False
            ne=max(ext,h[i]) if sd==-1 else min(ext,l[i])
            if ne!=ext or not ch and lv!=lv:
                if ne!=ext: ch=False; pb=False
                ext=ne; lv=(l[max(a,i-6):i+1].min() if sd==-1 else h[max(a,i-6):i+1].max()) if ne!=ext or lv!=lv else lv
                lv=l[max(a,i-6):i+1].min() if sd==-1 else h[max(a,i-6):i+1].max()
            if (sd==-1 and ext-hi>R) or (sd==1 and lo-ext>R): break
            if not ch:
                if (c[i]-lv)*sd>0: ch=True
                continue
            if (c[i]-o[i])*sd<0: pb=True; continue
            if pb and m[i]>=480 and i>a+3:
                if (sd==1 and c[i]>h[i-3:i].max()) or (sd==-1 and c[i]<l[i-3:i].min()):
                    x=l[i-6:i+1].min() if sd==1 else h[i-6:i+1].max(); out.append((float(i),float(sd),x-sd*.05*A[i])); break
    return np.array(out).reshape(-1,3)
def asia_sweep(b,tight=0.):
    m,w,s,e=dayloop(b,"Europe/London"); r=_asia(b.o,b.h,b.l,b.c,atr(b),m,s,e,tight); return out(b,r[:,0],r[:,1],r[:,2])
@njit
def _r4(h,l,c,m,s,e):
    out=[]
    for q in range(len(s)):
        hi=-1e18; lo=1e18; st=0; ext=0.
        for i in range(s[q],e[q]):
            if m[i]<240: hi=max(hi,h[i]); lo=min(lo,l[i]); continue
            if hi<lo: break
            if st==0:
                if c[i]>hi: st=-1; ext=h[i]
                elif c[i]<lo: st=1; ext=l[i]
            else:
                ext=max(ext,h[i]) if st==-1 else min(ext,l[i])
                if lo<=c[i]<=hi: out.append((float(i),float(st),ext)); st=0
                elif c[i]>hi and st==1: st=-1; ext=h[i]
                elif c[i]<lo and st==-1: st=1; ext=l[i]
    return np.array(out).reshape(-1,3)
def range4h(b): m,w,s,e=dayloop(b,"America/New_York"); r=_r4(b.h,b.l,b.c,m,s,e); return out(b,r[:,0],r[:,1],r[:,2])
@njit
def _orb(o,h,l,c,v,A,m,s,e,w,t0,t1,cut,mode,vr,cap,wk):
    # mode 0: limit at edge after close outside, stop opposite side. 1: retest candle closes outside, stop mid.
    # 2: like 1 but candle must be coloured, stop at its wick. 3: displacement + FVG/zone retest + engulf. 4: market on breakout close
    out=[]
    for q in range(len(s)):
        if wk and w[s[q]]>=5: continue
        hi=-1e18; lo=1e18; sd=0; z=np.nan
        for i in range(max(s[q],100),e[q]):
            if m[i]<t0: continue
            if m[i]<t1: hi=max(hi,h[i]); lo=min(lo,l[i]); continue
            if hi<lo or m[i]>=cut: break
            if cap>0 and hi-lo>cap*A[i]: break
            if sd==0:
                sd=1 if c[i]>hi else(-1 if c[i]<lo else 0)
                if sd==0: continue
                E=hi if sd==1 else lo; mid=(hi+lo)/2
                if mode==4:
                    out.append((float(i),float(sd),lo if sd==1 else hi,np.nan,0.)); break
                if mode==0: out.append((float(i),float(sd),lo if sd==1 else hi,E,float(cut-m[i]))); break
                if mode==3:
                    f=(l[i]>h[i-2]) if sd==1 else (h[i]<l[i-2])
                    if not(f and (c[i]-o[i-2])*sd>1.5*A[i]): break
                    z=l[i] if sd==1 else h[i]
                continue
            if (c[i]-mid)*sd<0: break
            if mode in(1,2):
                if (l[i]<=E if sd==1 else h[i]>=E) and (c[i]-E)*sd>0:
                    if mode==1: out.append((float(i),float(sd),mid,np.nan,0.)); break
                    if (c[i]-o[i])*sd>0: out.append((float(i),float(sd),(l[i] if sd==1 else h[i])-sd*.05*A[i],np.nan,0.)); break
            if mode==3 and (l[i]<=z if sd==1 else h[i]>=z) and (c[i]-o[i])*sd>0 and (c[i]-o[i-1])*sd>0 and (c[i-1]-o[i-1])*sd<0:
                out.append((float(i),float(sd),mid,np.nan,0.)); break
    return np.array(out).reshape(-1,5)
def orb(b,mode,tz="America/New_York",t0=570,t1=585,cut=720,cap=0.,vol=0.,wk=1):
    m,w,s,e=dayloop(b,tz); vr=b.v/sma(b.v,48); r=_orb(b.o,b.h,b.l,b.c,b.v,atr(b),m,s,e,w,t0,t1,cut,mode,vr,cap,wk)
    if vol: r=r[vr[r[:,0].astype(int)]>=vol]
    x=out(b,r[:,0],r[:,1],r[:,2]); x[:,3]=r[:,3]; x[:,4]=np.where(np.isnan(r[:,3]),np.nan,x[:,0]+r[:,4]*M); return x
def pat_orb(b):                            # + session reversal: trade against the London (3-9:30 NY) direction
    x=orb(b,3); m,d,w=local(b,"America/New_York"); g=pd.DataFrame(dict(d=d,m=m,o=b.o,c=b.c)); g=g[(g.m>=180)&(g.m<570)].groupby("d").agg(o=("o","first"),c=("c","last"))
    i=np.searchsorted(b.ct,x[:,0]); L=np.sign(g.c-g.o).reindex(d[i]).values; return x[L==-x[:,1]]
# ---------- Freqtrade repo ideas, re-written from their rules
def gh_vol(b): A=2*atr(b); d=b.c-sh(b.c); return two(b,d>sh(A),-d>sh(A),A)       # VolatilitySystem 3h
def gh_st3(b):
    x=sum(supertrend(b,p,m)[0] for m,p in((4,8),(7,9),(1,8))); return two(b,(x==3)&(sh(x)<3),(x==-3)&(sh(x)>-3),2*atr(b))
def gh_hlhb(b):
    r=rsi((b.o+b.c)/2,10); f,s=ema(b.c,5),ema(b.c,10); k=np.full(b.n,50.); a=adx(b)>25; return two(b,cross(r,k)&cross(f,s)&a,cross(k,r)&cross(s,f)&a,2*atr(b))
def gh_ema2050(b):
    f,s=ema(b.c,20),ema(b.c,50); hc=(b.o+b.h+b.l+b.c)/4; ho=(sh(b.o)+sh(b.c))/2; return two(b,cross(f,s)&(hc>f)&(hc>ho),cross(s,f)&(hc<f)&(hc<ho),2*atr(b))
def gh_macd(b):
    m=ema(b.c,12)-ema(b.c,26); s=S_(m).ewm(span=9,adjust=False).mean().values; L=(m>0)&(m>s); S=(m<0)&(m<s); p=lambda x:np.r_[False,x[:-1]]; return two(b,L&~p(L),S&~p(S),2*atr(b))
def gh_obv(b):
    ob=np.cumsum(np.sign(np.diff(b.c,prepend=b.c[0]))*b.v); e=S_(b.c).ewm(span=20,adjust=False).mean().values; u=ob>sh(ob); return two(b,cross(b.c,e)&u,cross(e,b.c)&~u,2*atr(b))
# ---------- simulator on 1m bars: market = next minute's open, stop first on ties, one position at a time
@njit
def sim(t,o,h,l,c,sig,R,hold):
    n=len(t); res=np.full((len(sig),6),np.nan); free=0
    for k in range(len(sig)):
        ts,sd,S,L,X=sig[k]
        if ts<free: continue
        i=np.searchsorted(t,ts)
        if i>=n-1 or t[i]-ts>600000: continue
        if L!=L: E=o[i]; j=i
        else:
            j=-1
            while i<n and t[i]<X:
                if (l[i]<L if sd==1 else h[i]>L): j=i; break      # must trade THROUGH the limit
                i+=1
            if j<0: continue
            E=min(L,o[j]) if sd==1 else max(L,o[j])
        r=(E-S)*sd
        if not r>E*5e-4: continue                                  # under 0.05%: not a tradable stop
        T=E+sd*R*r; q=j; out=np.nan; first=L==L
        while q<n and t[q]<t[j]+hold:
            if (l[q]<=S if sd==1 else h[q]>=S): out=-1. if q==j or (o[q]-S)*sd>0 else (o[q]-E)*sd/r; break
            if not first and (h[q]>=T if sd==1 else l[q]<=T): out=R; break
            first=False; q+=1
        if out!=out: q=min(q,n-1); out=(c[q]-E)*sd/r
        if q>=n-1: continue                                       # still open at the end of data
        res[k]=(t[j],sd,out,r/E,E,t[q]); free=t[q]+60000
    return res[~np.isnan(res[:,0])]
