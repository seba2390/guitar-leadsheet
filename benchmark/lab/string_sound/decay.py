"""How each overtone dies away, up to 1.4 s after the attack: does it tell the string beyond what the network already hears?
decay.py cut (songs6.npz -> decay.npy) | decay.py test"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,time,numpy as np
from pathlib import Path
from multiprocessing import Pool
from clips import spec,at,hz,SR
AT=(.06,.13,.22,.35,.5,.7,1.,1.4); KS=np.arange(1,17)
def levels(y,t,f,dur):
    """AT x 16 overtones in dB, nan after the note"""
    L=np.full((len(AT),16),np.nan,np.float32)
    for i,w in enumerate(AT):
        if w>max(dur,.13)+.03: break
        S=spec(y,t+w); L[i]=20*np.log10(np.max([at(S,f*KS*2**(c/1200)) for c in(-15,0,15,30)],0)+1e-7)
    return L
def song(a):
    import soundfile as sf
    k,i,t,p,off,dur=a; y,_=sf.read(f"stems/{k}.flac",dtype="float32"); return i,np.stack([levels(y,*x) for x in zip(t,hz(p)*2**(off/1200),dur)])
def cut():
    d=np.load("songs6.npz"); T=time.time(); so=d["song"]; J=[(k,i:=np.flatnonzero(so==k),d["t"][i],d["pitch"][i],d["off"][i],d["dur"][i]) for k in np.unique(so)]; X=np.zeros((len(so),len(AT),16),np.float32)
    with Pool(5) as p:
        for i,L in p.imap_unordered(song,J): X[i]=L
    np.save("decay.npy",X); print(X.shape,round(time.time()-T),"s; still sounding at each moment",np.isfinite(X[:,:,0]).mean(0).round(2))
def test():
    import torch,st
    from torch import nn
    torch.set_num_threads(4); d=np.load("songs6.npz"); X=np.load("decay.npy"); y=d["string"]; fo=np.array([st.fold(a) for a in d["artist"]]); fr=d["pitch"][:,None]-d["tuning"]; ok=(fr>=0)&(fr<=22); g=np.zeros((len(y),6),np.float32)
    for f in range(5): g[fo==f]=np.load(f"st6/all_{f}.npy")
    miss=~np.isfinite(X); r=np.where(miss,0,X-X[:,:1]); lev=X[:,0]-X[:,0].max(1,keepdims=True); base=np.c_[np.clip(g,-9,0)/3,np.eye(53)[np.clip(d["pitch"]-36,0,52)],np.clip(fr,-12,24)/12.,ok]; dec=np.c_[np.clip(r[:,1:]/20,-3,1).reshape(len(y),-1),miss[:,:,0]]
    so=d["song"]; m=lambda r,q:100*np.mean([r[q&(so==s)].mean() for s in np.unique(so) if (q&(so==s)).sum()>=15]); F=d["fret"]
    def go(nm,Z):
        Z=torch.from_numpy(np.nan_to_num(Z).astype(np.float32)); O=torch.from_numpy(ok); G=torch.from_numpy(np.clip(g,-9,0)); Y=torch.from_numpy(y).long(); out=np.zeros((len(y),6))
        for f in range(5):
            torch.manual_seed(f); tr=np.flatnonzero(fo!=f); te=np.flatnonzero(fo==f); w=torch.from_numpy(st.fair(d,tr)); net=nn.Sequential(nn.Dropout(.1),nn.Linear(Z.shape[1],96),nn.ReLU(),nn.Dropout(.3),nn.Linear(96,48),nn.ReLU(),nn.Linear(48,6)); nn.init.zeros_(net[-1].weight); opt=torch.optim.AdamW(net.parameters(),1.5e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1.5e-3,total_steps=1500); tr=torch.from_numpy(tr)
            for _ in range(1500): i=tr[torch.multinomial(w,256,replacement=True)]; l=nn.functional.cross_entropy((net(Z[i])+G[i]).masked_fill(~O[i],-99),Y[i],label_smoothing=.05); opt.zero_grad(); l.backward(); opt.step(); sch.step()
            net.eval()
            with torch.no_grad(): out[te]=(net(Z[te])+G[te]).masked_fill(~O[te],-99).numpy()
        r=out.argmax(1)==y; print(f"{nm:34s} all {m(r,F>=0):.2f}  0-4 {m(r,F<5):.1f}  5-7 {m(r,(F>4)&(F<8)):.1f}  8-9 {m(r,(F>7)&(F<10)):.1f}  10+ {m(r,F>9):.1f}",flush=True)
    r=np.where(ok,g,-99).argmax(1)==y; print(f"today's network                    all {m(r,F>=0):.2f}")
    go("corrected, nothing new",base); go("corrected, with the dying away",np.c_[base,dec]); go("dying away and first levels",np.c_[base,dec,np.clip(lev/40,-2,0)])
if __name__=="__main__": cut() if sys.argv[1]=="cut" else test()
