"""On the songs: a network of its own for one, two and three notes at once, against the shared one (st6/all_*.pt), on artists
neither heard. Each learns made-up notes and GuitarSet first, then the songs too, all with just as many notes at once.
separate.py JOB JOBS | separate.py show"""
import os
os.environ.update(MOST="6",ST_SONGS="songs6.npz",ST_OUT="st6",ST_MADE="synth6_*.npz",NET_CH="48",NET_HID="256")
import sys,time,glob,numpy as np,torch,many as A,st,zero
from pathlib import Path
O=Path("own"); O.mkdir(exist_ok=True)
def job(j,J):
    torch.set_num_threads(4); D,d=st.songs(); G,g=A.load(); S,_=zero.made(sorted(glob.glob(st.MADE))); fo=np.array([st.fold(a) for a in d["artist"]]); ns=(S["O"].float().amax((1,2))>0).numpy()*1; sn=np.round(S["near"].float().sum(1).numpy()).astype(int)+1
    for k in(1,2,3):
        gi=np.flatnonzero(g["n"]==k); si=np.flatnonzero(sn==k); E={q:torch.cat([D[q],G[q][gi],S[q][si]]) for q in D}; a,b,c=len(d["n"]),len(gi),len(si); start=None
        for f in range(5):
            if (5*(k-1)+f)%J!=j or (O/f"{k}_{f}.npy").exists(): continue
            t=time.time()
            if start is None: w=np.zeros(a+b+c); w[a:a+b]=.3/b; w[a+b:]=.7/c; first=A.fit(E,np.arange(a+b+c),True,4000,w=w); start={q:v.clone() for q,v in first.state_dict().items()}
            tr=np.flatnonzero((fo!=f)&(d["n"]==k)); te=np.flatnonzero((fo==f)&(d["n"]==k)); w=np.zeros(a+b+c); w[tr]=st.fair(d,tr)*.55; w[a:a+b]=.15/b; w[a+b:]=.3/c; net=A.Net(True); net.load_state_dict(start); net=A.fit(E,np.arange(a+b+c),True,3500,w=w,smooth=.1,seed=f,net=net,lr=1e-3); np.save(O/f"{k}_{f}.npy",A.logp(net,D,te)); print(k,f,len(tr),b,c,round(time.time()-t),"s",flush=True)
def show():
    D,d=st.songs(); fo=np.array([st.fold(a) for a in d["artist"]]); y=d["string"]; sh=np.zeros((len(y),6))
    for f in range(5): sh[fo==f]=np.load(f"st6/all_{f}.npy")
    for k in(1,2,3):
        own=np.concatenate([np.load(O/f"{k}_{f}.npy").argmax(1)==y[(fo==f)&(d["n"]==k)] for f in range(5)]); sha=np.concatenate([sh[(fo==f)&(d["n"]==k)].argmax(1)==y[(fo==f)&(d["n"]==k)] for f in range(5)]); so=np.concatenate([d["song"][(fo==f)&(d["n"]==k)] for f in range(5)]); u=[s for s in np.unique(so) if (so==s).sum()>=10]; m=lambda v:100*np.mean([v[so==s].mean() for s in u]); print(f"{k} at once, {len(own)} notes, {len(u)} songs: shared {m(sha):.1f}%, its own {m(own):.1f}%")
if __name__=="__main__": show() if sys.argv[1]=="show" else job(*map(int,sys.argv[1:3]))
