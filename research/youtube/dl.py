# Binance spot 1m archive -> compact per-symbol parquet (float32 prices are too coarse: keep float64)
import io,sys,zipfile,concurrent.futures as cf,numpy as np,requests
import os; L=os.environ.get("YT_LAB","yt_lab"); os.makedirs(L+"/raw",exist_ok=True); S=sys.argv[1]; B="https://data.binance.vision/data/spot"
def get(u):
    for _ in range(4):
        try:
            r=requests.get(u,timeout=60)
            if r.status_code==404: return None
            if r.status_code==200: return r.content
        except Exception: pass
    raise RuntimeError(u)
def parse(c):
    z=zipfile.ZipFile(io.BytesIO(c)); b=z.read(z.namelist()[0])
    if not b[:1].isdigit(): b=b.split(b"\n",1)[1]
    a=np.loadtxt(io.BytesIO(b),delimiter=",",usecols=(0,1,2,3,4,5,9))
    t=a[:,0]; t[t>1e14]//=1000; return a
urls=[f"{B}/monthly/klines/{S}/1m/{S}-1m-{y}-{m:02d}.zip" for y in range(2020,2027) for m in range(1,13) if (y,m)<(2026,12)]
urls+=[f"{B}/daily/klines/{S}/1m/{S}-1m-2026-12-{d:02d}.zip" for d in range(1,22)]
def f(u):
    c=get(u); return None if c is None else parse(c)
with cf.ThreadPoolExecutor(10) as ex: r=[x for x in ex.map(f,urls) if x is not None]
a=np.concatenate(r); a=a[np.unique(a[:,0],return_index=True)[1]]
np.save(f"{L}/raw/{S}.npy",a); print(S,a.shape)
