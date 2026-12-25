"""Would more songs help? The network of the second round, given only a part of the other artists. curve.py PERCENT JOB JOBS | show"""
import os
os.environ.update(MOST="6",ST_SONGS="songs6.npz",ST_OUT="curve",ST_MADE="synth6_*.npz",NET_CH="48",NET_HID="256",ST_PRE="st6/pre.pt")
import sys,time,numpy as np,torch
from pathlib import Path
import many as A,st
O=Path("curve"); O.mkdir(exist_ok=True)
def job(pc,j,J):
    torch.set_num_threads(4); D,d=st.songs(); G,g=A.load(); fo=np.array([st.fold(a) for a in d["artist"]]); E,b,c=st.mixed(D,G,np.flatnonzero(g["n"]<=6)); a=len(d["n"])
    for f in range(5)[j::J]:
        o=O/f"{pc}_{f}.npy"
        if o.exists(): continue
        t=time.time(); who=np.unique(d["artist"][fo!=f]); who=np.random.default_rng(f).permutation(who); who=who[:max(1,round(len(who)*pc/100))]; tr=np.flatnonzero((fo!=f)&np.isin(d["artist"],who)); w=np.zeros(a+b+c); w[tr]=st.fair(d,tr)*.55; w[a:a+b]=.15/b; w[a+b:]=.3/c; net=A.Net(True); net.load_state_dict(torch.load(st.PRE)); net=A.fit(E,np.arange(a+b+c),True,5000,w=w,smooth=.1,seed=f,net=net,lr=1e-3); np.save(o,A.logp(net,D,np.flatnonzero(fo==f))); print(pc,f,len(who),"artists",len(tr),"clips",round(time.time()-t),"s",flush=True)
def show():
    d=np.load("songs6.npz"); y,so,fr=d["string"],d["song"],d["fret"]; fo=np.array([st.fold(a) for a in d["artist"]]); m=lambda r,q:100*np.mean([r[q&(so==s)].mean() for s in np.unique(so) if (q&(so==s)).sum()>=15]); z=np.zeros((len(y),6)); pre=A.Net(True); pre.load_state_dict(torch.load(st.PRE)); D,_=st.songs(); L={"no songs":A.logp(pre.eval(),D,np.arange(len(y)))}
    for n,p in(("33%","curve/33"),("66%","curve/66"),("all","st6/all")):
        if not all(Path(f"{p}_{f}.npy").exists() for f in range(5)): continue
        q=np.zeros((len(y),6))
        for f in range(5): q[fo==f]=np.load(f"{p}_{f}.npy")
        L[n]=q
    for n,q in L.items(): r=q.argmax(1)==y; print(f"{n:9s} all {m(r,fr>=0):.1f}  0-4 {m(r,fr<5):.1f}  5-7 {m(r,(fr>4)&(fr<8)):.1f}  8-9 {m(r,(fr>7)&(fr<10)):.1f}  10+ {m(r,fr>9):.1f}")
if __name__=="__main__": show() if sys.argv[1]=="show" else job(*map(int,sys.argv[1:4]))
