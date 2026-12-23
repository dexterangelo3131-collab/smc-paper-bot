from lib import *
def got_set():
    g=set()
    for m in pd.date_range("2003-01-01","2027-01-01",freq="MS"):
        for q in (5,10,15,20,25,m.days_in_month):
            x=m+pd.Timedelta(days=min(q,m.days_in_month)-1)
            while x.dayofweek>4: x-=pd.Timedelta(days=1)
            g.add(x)
    return g
def trades(ks=(2,3),stops=(.25,.4),other=False):
    d=load("USDJPY"); jt=d.index.tz_convert("Asia/Tokyo"); jd=jt.tz_localize(None).normalize()
    m=np.isin(jd.values,np.array(sorted(got_set()),dtype="datetime64[ns]").astype(jd.values.dtype)); m=~m if other else m
    ei=np.flatnonzero((jt.hour==3)&m); pat=agg(d,"day").query("n>=12").atr.shift().reindex(d.day.values).values
    R=[]
    for s in stops:
        for k in (*ks,99): R.append(run(d,ei,np.ones(len(ei),int),(s if k<99 else 1.)*pat[ei],k,7).assign(name=f"stop{s if k<99 else 1.}ATR",k=k))
    return pd.concat(R)
def show(T,ps):
    for (n,k),t in T.groupby(["name","k"]):
        t=t.assign(bp=t.n*t.sdp*1e4)
        for a,b in ps:
            q=t[(t.t>=a)&(t.t<b)]; print(n,k,a,b,"n",len(q),"win %.3f net %+.3fR CI %+.3f %+.3f | %+.2f bp"%((q.n>0).mean(),q.n.mean(),*ci(q),q.bp.mean()))
if __name__=="__main__": show(trades(),(("2004","2015"),("2015","2021")))
