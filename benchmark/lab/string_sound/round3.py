"""Third round: does more variety help on artists never heard? The songs' clips, and the same songs again as four other guitars
each (songs.py with VARY). 'sure' leaves out the clips whose string the earlier networks, that never heard the artist, are sure
is another (a tab's guess, or a misplaced note); it is tested on all clips all the same. round3.py JOB JOBS | show"""
import os
os.environ.update(MOST="6",ST_SONGS="songs6.npz",ST_OUT="st7",ST_MADE="synth6_*.npz",NET_CH="48",NET_HID="256",ST_PRE="st6/pre.pt")
import sys,glob,time,numpy as np,torch,many as A,st
from pathlib import Path
O=Path("st7"); KINDS=("more","more sure")
def job(j,J):
    torch.set_num_threads(5); T=[(k,f) for k in KINDS for f in range(5)]; D,d=st.songs(); G,g=A.load(); fo=np.array([st.fold(a) for a in d["artist"]]); y=d["string"]; P=np.zeros((len(y),6))
    for f in range(5): P[fo==f]=(np.load(f"st6/all_{f}.npy")+np.load(f"st6/all_b_{f}.npy"))/2
    q=np.exp(P); wrong=(q[np.arange(len(y)),y]<.04)&(q.max(1)>.85)
    if j==0: print("left out as unsure %.3f of the clips"%wrong.mean(),flush=True)
    V=[st.songs(v) for v in sorted(glob.glob("vary6_*.npz"))]; vd={k:np.concatenate([v[1][k] for v in V]) for k in("song","string","artist","program","n")}; E0,b,c=st.mixed(D,G,np.flatnonzero(g["n"]<=6)); E={k:torch.cat([E0[k],*[v[0][k] for v in V]]) for k in E0}; a=len(y); e=len(vd["n"]); vf=np.array([st.fold(x) for x in vd["artist"]])
    for k,f in T[j::J]:
        o=O/f"{k.replace(' ','_')}_{f}.npy"
        if o.exists(): continue
        t=time.time(); keep=~wrong if "sure" in k else np.ones(a,bool); tr=np.flatnonzero((fo!=f)&keep); te=np.flatnonzero(fo==f); tv=np.flatnonzero(vf!=f); w=np.zeros(a+b+c+e); w[tr]=st.fair(d,tr)*.3; w[a:a+b]=.12/b; w[a+b:a+b+c]=.23/c; w[a+b+c+tv]=st.fair(vd,tv)*.35
        net=A.Net(True); net.load_state_dict(torch.load(st.PRE)); net=A.fit(E,np.arange(a+b+c+e),True,7000,w=w,smooth=.1,seed=f,net=net,lr=1e-3); np.save(o,A.logp(net,D,te)); torch.save(net.state_dict(),o.with_suffix(".pt")); print(k,f,len(tr),len(tv),round(time.time()-t),"s",flush=True)
def show():
    d=np.load("songs6.npz",allow_pickle=True); y=d["string"]; n=d["n"]; so=d["song"]; fo=np.array([st.fold(a) for a in d["artist"]]); L={}
    for nm,p in(("round two","st6/all"),("more","st7/more"),("more sure","st7/more_sure")):
        z=np.zeros((len(y),6))
        for f in range(5): z[fo==f]=np.load(f"{p}_{f}.npy")
        L[nm]=z
    L["round two + more sure"]=L["round two"]+L["more sure"]; L["all three"]=sum(L[k] for k in("round two","more","more sure"))
    for nm,z in L.items():
        r=z.argmax(1)==y; print(f"{nm:24s}"+"  ".join(f"{k}: {100*np.mean([r[(so==s)&(n==k)].mean() for s in np.unique(so) if ((so==s)&(n==k)).sum()>=15]):.1f}" for k in range(1,7)))
if __name__=="__main__": show() if sys.argv[1]=="show" else job(int(sys.argv[1]),int(sys.argv[2]))
