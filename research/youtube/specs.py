"""Every strategy and timeframe tested."""
import strats as s
from strats import M,H,D
SY=["BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT"]
def specs(a):
    B={k:s.bars(a,v) for k,v in {"5m":5*M,"15m":15*M,"1h":H,"3h":3*H,"4h":4*H,"8h":8*H}.items()}; f=B["5m"]
    g=lambda n,fn,tfs:[(n,tf,(lambda fn=fn,tf=tf:fn(B[tf]))) for tf in tfs]
    L=g("YT EMA200+RSI+engulfing",s.ema_rsi_engulf,["5m","15m","1h","4h"])+g("YT DEMA200+Supertrend",s.dema_st,["15m","1h","4h"])+g("YT Supertrend(8,4)+EMA200",s.st_ema200,["1h","4h"])
    L+=g("YT Bollinger squeeze",s.bb_squeeze,["1h","4h","8h"])+[("YT mean reversion BB","1h",lambda:s.mr_bb(B["1h"],B["4h"]))]
    L+=g("YT 9/20 EMA at level",s.ema_cross_level,["5m","15m","1h","4h"])+g("YT break and retest",s.break_retest,["15m","1h","4h"])
    L+=g("YT supply/demand (TradingLab)",s.sd_tradinglab,["15m","1h","4h"])+g("YT supply/demand (Pat)",s.sd_pat,["15m","1h","4h"])
    L+=[("YT Asia sweep","5m",lambda:s.asia_sweep(f)),("YT Asia sweep, tight range","5m",lambda:s.asia_sweep(f,8.)),("YT 4h range re-entry","5m",lambda:s.range4h(f)),
        ("YT NY ORB basic","5m",lambda:s.orb(f,0)),("YT NY ORB retest","5m",lambda:s.orb(f,1)),("YT NY ORB retest+colour","5m",lambda:s.orb(f,2)),
        ("YT NY ORB displacement","5m",lambda:s.orb(f,3)),("YT NY ORB displ.+London reversal","5m",lambda:s.pat_orb(f)),
        ("YT Asia ORB compact+volume","5m",lambda:s.orb(f,4,"UTC",0,60,480,6.,1.1,0))]
    L+=g("GH volatility breakout",s.gh_vol,["3h","1h"])+g("GH triple Supertrend",s.gh_st3,["1h","4h"])+g("GH hlhb",s.gh_hlhb,["1h","4h"])+g("GH EMA20/50+HA",s.gh_ema2050,["1h","4h"])+g("GH MACD zero",s.gh_macd,["1h","4h"])+g("GH EMA20+OBV",s.gh_obv,["1h","4h"])
    return L
TF={"5m":5*M,"15m":15*M,"1h":H,"3h":3*H,"4h":4*H,"8h":8*H}
