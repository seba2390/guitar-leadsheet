"""How far to trust the sound, note by note: a small network that weighs the engine's fingering network and the sound against
each other, tested on artists it never saw. mixer.py SOUND PITCH [fingering|all]"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,pickle,numpy as np,torch
from pathlib import Path
from torch import nn
from multiprocessing import get_context
B=Path.home()/"leadsheet-bench/strings"; sys.path.insert(0,str(B/"repo"))
from leadsheet.guitar.fingering import over_song
from st import fold
F=Path("full"); BAD=-9.
def lsm(x): x=x-x.max(1,keepdims=True); return x-np.log(np.exp(x).sum(1,keepdims=True))
def hand(t,fr,lp,ok,reach,width=2.):
    """for each note and string: how well that fret sits with where the notes around it are likely to be"""
    n=len(t); out=np.zeros((n,6)); p=np.exp(lp)*ok; op=fr==0; a=np.searchsorted(t,t-reach); b=np.searchsorted(t,t+reach)
    for i in range(n):
        j=np.r_[max(a[i],i-24):i,i+1:min(b[i],i+25)]
        if not len(j): continue
        q=(p[j][None]*np.where(op[j][None],.6,np.exp(-((fr[j][None]-fr[i][:,None,None])/width)**2/2))).sum(2); w=np.exp(-np.abs(t[j]-t[i])/reach*1.5); out[i]=(np.log(q+.03)*w).sum(1)/w.sum()
    return np.where(op,0,out-np.where(ok,out,-9).max(1,keepdims=True))
def feats(k,sound,plain,D):
    d=D[k]; q=np.load(F/f"{k}.npz"); q={x:q[x] for x in("n","rise","rel","share","level")}; h,p=np.load(F/f"{k}.{sound}.npy"),np.load(F/f"{k}.{plain}.npy"); fr=d["pitch"][:,None]-np.array(d["strings"]); ok=(fr>=0)&(fr<=19); m=lambda x:np.where(ok,np.maximum(x-np.where(ok,x,-99).max(1,keepdims=True),BAD),BAD); t=d["start"]
    c=lsm(np.where(ok,-d["cost"],-60)); h_=lsm(np.where(ok,h,-60)); llr=np.where(ok,h-p,0); sharp=float(np.mean(np.where(ok,llr,-9).max(1)-np.where(ok,llr,9).min(1))); ent=-(np.exp(h_)*h_).sum(1)
    per=np.stack([m(c),m(h_),np.where(ok,llr-np.where(ok,llr,-99).max(1,keepdims=True),BAD).clip(BAD),m(over_song(d["pitch"],h_.clip(BAD))),m(over_song(d["pitch"],llr.clip(-6,6))),hand(t,fr,c,ok,1.5),hand(t,fr,h_,ok,1.5),hand(t,fr,h_,ok,6.),hand(t,fr,lsm(np.where(ok,c+.5*h_,-60)),ok,4.),fr/12.,(fr==0)*1.,np.tile(np.eye(6)[3],(len(fr),1))],2)
    glob=np.c_[np.minimum(q["n"],6)/6,np.clip(q["rise"],-5,20)/10,np.clip(q["rel"],0,2),q["share"],ent,np.full(len(fr),np.mean(ent)),np.full(len(fr),sharp),np.full(len(fr),np.mean(q["share"])),np.sort(c,1)[:,-1],np.sort(h_,1)[:,-1]]
    return per.astype(np.float32),glob.astype(np.float32),ok,d["string"]
class Mix(nn.Module):
    def __init__(s,a,b,sel): super().__init__(); s.sel=sel; s.n=nn.Sequential(nn.Linear(len(sel)+b,48),nn.ReLU(),nn.Dropout(.1),nn.Linear(48,32),nn.ReLU(),nn.Linear(32,1)); s.w=nn.Linear(len(sel),1); nn.init.zeros_(s.w.weight); s.w.weight.data[0,0]=1.
    def forward(s,x,g,ok): x=x[...,s.sel]; return (s.w(x)+s.n(torch.cat([x,g[:,None].expand(-1,6,-1)],2)))[...,0].masked_fill(~ok,-1e4)
def run(a):
    f,X,art,sel,seed=a; torch.set_num_threads(1); torch.manual_seed(seed); tr=[k for k in X if fold(art[k])!=f]; te=[k for k in X if fold(art[k])==f]; T=[torch.from_numpy(np.concatenate([X[k][j] for k in tr])) for j in range(4)]; w=torch.from_numpy(np.concatenate([np.full(len(X[k][3]),1/len(X[k][3])**.7) for k in tr])); net=Mix(X[tr[0]][0].shape[2],X[tr[0]][1].shape[1],sel); opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=.03); S=1500; sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=S)
    for _ in range(S): i=torch.multinomial(w,512,replacement=True); o=net(T[0][i],T[1][i],T[2][i]); l=nn.functional.cross_entropy(o,T[3][i].long(),label_smoothing=.02); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad(): return {k:torch.log_softmax(net(*[torch.from_numpy(z) for z in X[k][:3]]),1).numpy() for k in te}
SETS={"fingering only":[0,9,10],"fingering + hand":[0,5,9,10],"+ sound":[0,1,2,9,10],"+ sound, song":[0,1,2,3,4,9,10],"all":list(range(11))}
if __name__=="__main__":
    D=pickle.load(open("d.pkl","rb")); s,p=sys.argv[1:3]; ks=[k for k in sorted(D) if (F/f"{k}.{s}.npy").exists() and (F/f"{k}.{p}.npy").exists()]
    with get_context("spawn").Pool(4) as pool:
        X=dict(zip(ks,pool.starmap(feats,[(k,s,p,{k:D[k]}) for k in ks]))); art={k:D[k]["artist"] for k in ks}; base=np.array([(np.where(X[k][2],-D[k]["cost"],-99).argmax(1)==D[k]["string"]).mean() for k in ks]); print(f"{len(ks)} songs; the engine's fingering {100*base.mean():.1f}")
        for nm,sel in SETS.items():
            Y=[{} for _ in range(2)]; r=pool.map(run,[(f,X,art,sel,sd) for sd in range(2) for f in range(5) if any(fold(art[k])==f for k in ks)]); O={}
            for z in r:
                for k,v in z.items(): O[k]=O.get(k,0)+v/2
            a=np.array([(O[k].argmax(1)==D[k]["string"]).mean() for k in ks]); e=a-base; low=base<.7; print(f"{nm:18s}{100*a.mean():6.1f}  up {(e>.005).sum()} down {(e<-.005).sum()}  songs under 70%: {100*base[low].mean():.1f} -> {100*a[low].mean():.1f} ({low.sum()})  worst change {100*e.min():.1f}",flush=True)
            np.save(F/f"mixed_{s}_{nm.replace(' ','_')}.npy",O,allow_pickle=True)
