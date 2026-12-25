"""Sixth round: the practice songs of band.py, whose strings are certain, and the newly added train songs. Artists never heard, as before.
sixth.py KIND JOB JOBS | show.  KIND, joined by +: 'band' practice songs; 'new' the new songs' clips; 'even' each pitch as often from
every string; 'only' no real songs at all: how far do the practice songs carry by themselves?; 'big' a larger network, longer"""
import os
os.environ.update(MOST="6",ST_SONGS="songs6.npz",ST_MADE="synth6_*.npz",ST_PRE="st6/pre.pt",ST_OUT="st10"); os.environ.setdefault("NET_CH","48"); os.environ.setdefault("NET_HID","256")
import sys,time,numpy as np,torch
from pathlib import Path
O=Path("st10"); O.mkdir(exist_ok=True); BAND=os.environ.get("BAND","band.npz"); TAG=os.environ.get("TAG","")
def job(kind,j,J):
    import many as A,st,zero,glob
    from fourth import even
    K=kind.split("+"); torch.set_num_threads(int(os.environ.get("ST_THREADS","4"))); D,d=st.songs(); d={k:d[k] for k in("song","string","artist","program","n","pitch","fret")}; own=len(d["n"])
    if "new" in K: N,n=st.songs("new6.npz"); D={k:torch.cat([D[k],N[k]]) for k in D}; d={k:np.concatenate([d[k],n[k]]) for k in d}
    G,g=A.load(); gn=np.flatnonzero(g["n"]<=6); S,_=zero.made(sorted(glob.glob(st.MADE))); fo=np.array([st.fold(a) for a in d["artist"]]); parts=[D,{k:G[k][gn] for k in D},S]; shares=[.55,.15,.30]; w=[None,np.ones(len(gn)),np.ones(len(S["midi"]))]
    if "band" in K:
        b=np.load(BAND); m=b["pitch"]; op=b["tuning"]; Bd={k:torch.from_numpy(b[k]) for k in("P","M","O","near")}; Bd.update(midi=torch.from_numpy(m).long(),fret=torch.from_numpy(m[:,None]-op).long(),string=torch.from_numpy(b["string"]).long()); u,q,c=np.unique(b["song"],return_inverse=True,return_counts=True); parts.append(Bd); w.append(1/np.sqrt(c[q])); shares=[.42,.06,.12,.40]
    if "only" in K: shares[0]=0
    E={k:torch.cat([p[k] for p in parts]) for k in D}; del parts; at=np.r_[0,len(d["n"]),np.cumsum([len(x) for x in w[1:]])+len(d["n"])]; mi,se=E["midi"].numpy(),E["string"].numpy()
    for f in ([0] if "only" in K else range(5)[j::J]):
        o=O/f"{kind}{TAG}_{f}.npy"
        if o.exists(): continue
        t=time.time(); tr=np.flatnonzero(fo!=f); W=np.zeros(at[-1]); W[tr]=st.fair(d,tr)
        for i in range(1,len(w)): W[at[i]:at[i+1]]=w[i]
        for i in range(len(w)):
            z=np.arange(at[i],at[i+1]); z=z[W[z]>0]; W[z]*=shares[i]/W[z].sum()
            if "even" in K and shares[i]: W[z]=even(W[z],mi[z],se[z])
        torch.manual_seed(f); net=A.Net(True)
        if os.environ["NET_CH"]=="48": net.load_state_dict(torch.load(st.PRE))
        net=A.fit(E,np.arange(at[-1]),True,int(os.environ.get("STEPS","6000")),w=W/W.sum(),smooth=.1,seed=f,net=net,lr=1e-3); torch.save(net.state_dict(),o.with_suffix(".pt")); te=np.arange(own) if "only" in K else np.flatnonzero((fo==f)&(np.arange(len(fo))<own)); q=A.logp(net,D,te); np.save(o,q); print(kind+TAG,f,"clips right %.2f"%(100*(q.argmax(1)==d["string"][te]).mean()),round(time.time()-t),"s",flush=True)
def show():
    import st
    d=np.load("songs6.npz"); y,so,fr,n=d["string"],d["song"],d["fret"],d["n"]; fo=np.array([st.fold(a) for a in d["artist"]]); m=lambda r,q:100*np.mean([r[q&(so==s)].mean() for s in np.unique(so) if (q&(so==s)).sum()>=15]); L={"today's":"st6/all","even":"st8/even"}|{f.name[:-6]:str(f)[:-6] for f in sorted(O.glob("*_0.npy"))}
    for k,p in L.items():
        q=np.zeros((len(y),6))
        if "only" in k: q=np.load(f"{p}_0.npy")
        elif all(Path(f"{p}_{f}.npy").exists() for f in range(5)):
            for f in range(5): q[fo==f]=np.load(f"{p}_{f}.npy")
        else: continue
        r=q.argmax(1)==y; print(f"{k:18s} all {m(r,fr>=0):.1f}  0-4 {m(r,fr<5):.1f}  5-7 {m(r,(fr>4)&(fr<8)):.1f}  8-9 {m(r,(fr>7)&(fr<10)):.1f}  10+ {m(r,fr>9):.1f}  one at a time {m(r,n==1):.1f}")
if __name__=="__main__": show() if sys.argv[1]=="show" else job(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
