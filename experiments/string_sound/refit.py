"""The engine's fingering network, taught to listen to the new sound network instead of FretNet: it goes on from the five-fold
models, so it never saw the artist it is tested on. Notes as in the tab. refit.py SOUND STEPS FOLD | refit.py SOUND show"""
import os
os.environ["OMP_NUM_THREADS"]="3"
import sys,pickle,time,numpy as np,torch
from pathlib import Path
B=Path.home()/"leadsheet-bench/strings"; sys.path.insert(0,str(B/"repo"))
from leadsheet.guitar import fingering
from benchmark import catalog,train_fingering as T
F=Path("full"); D=pickle.load(open("d.pkl","rb")); OUT=Path("refit"); OUT.mkdir(exist_ok=True)
def recordings(name):
    R={}
    for k,d in D.items():
        f=F/f"{k}.{name}.npy"
        if f.exists(): R[k]=(T.fold(d["artist"]),d["start"],d["pitch"],d["end"]-d["start"],np.minimum(-np.load(f),fingering.FAINT),d["string"],np.array(d["strings"]))
    return R
def practice(songs,recs,batch,rng,real,quiet=.15):
    bank=T.sounds(recs); L=T.LENGTH; pick=np.array([len(r[1])**.3 for r in recs]); pick/=pick.sum()
    while True:
        W=np.zeros((batch,L,3),np.int64); X=np.zeros((batch,L,22),np.float32); Y=np.full((batch,L),T.NOBODY)
        for i in range(batch):
            if rng.random()<real: st,p,ln,ear,s,op=recs[rng.choice(len(recs),p=pick)][1:]
            else: st,p,ln,ear,s,op=T.band(songs[rng.integers(len(songs))],rng,bank)
            o=fingering.in_order(st,p); ear=fingering.ears(ear,p)[o] if rng.random()>quiet else None; a=rng.integers(max(len(o)-L,0)+1); keep=np.arange(a,min(a+L,len(o))); keep=keep[rng.random(len(keep))>=rng.uniform(0,.2)]; at=o[keep]; w,x=fingering.inputs(st[at],p[at],ln[at],None if ear is None else ear[keep],op); W[i,:len(at)],X[i,:len(at)],Y[i,:len(at)]=w,x,s[at]
        yield torch.from_numpy(W),torch.from_numpy(X),torch.from_numpy(Y)
def score(net,r,ear,EAR=None,strings=None):
    _,st,p,ln,e,s,op=r; notes=[{"start":a,"end":a+b,"pitch":int(c)} for a,b,c in zip(st,ln,p)]; old=fingering.EAR; fingering.EAR=old if EAR is None else EAR; c=fingering.string_costs(notes,net,e if ear else None,op); fingering.EAR=old; return float((c.argmin(1)==s).mean()),c
if __name__=="__main__":
    name=sys.argv[1]; R=recordings(name)
    if sys.argv[2]=="show":
        X={}
        for f in OUT.glob(f"{name}_*.pkl"): X.update(pickle.load(open(f,"rb")))
        A=np.array([X[k][:len(X[k])-1] for k in X],float)*100; print(len(X),"songs"); H=["before","before, sound added x.2","x.5","x1","taught, x0","taught, x.2","taught, x.5","taught, no sound"]
        for j,h in enumerate(H): e=A[:,j]-A[:,0]; low=A[:,0]<70; print(f"{h:26s}{A[:,j].mean():6.2f}  up {(e>.5).sum()} down {(e<-.5).sum()}  under 70%: {A[low,j].mean():.1f} ({low.sum()})")
        sys.exit()
    torch.set_num_threads(3); steps,k=int(sys.argv[2]),int(sys.argv[3]); tr=[r for r in R.values() if r[0]!=k]; te={n:r for n,r in R.items() if r[0]==k}; net=fingering.build(); net.load_state_dict({q:v.float() for q,v in torch.load(f"folds/strings-fold{k}.pt",map_location="cpu").items()}); net.eval(); before={n:(score(net,r,False)[0],*[score(net,r,False)[0] if not w else float(((score(net,r,False)[1]+w*(r[4]+fingering.over_song(r[2],r[4]))).argmin(1)==r[5]).mean()) for w in(.2,.5,1)]) for n,r in te.items()}
    songs=[]
    for s in catalog.train_songs():
        if s.id in D and T.fold(s.artist)!=k and catalog.tab_of(s.id):
            try: q=T.parts(s)
            except Exception: continue
            if q[1]: songs.append(q)
    print(k,len(tr),"recordings",len(songs),"tabs",flush=True); torch.manual_seed(k); net.train(); opt=torch.optim.AdamW(net.parameters(),2e-4,weight_decay=.01); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-4,total_steps=steps,pct_start=.1); g=practice(songs,tr,16,np.random.default_rng(k),.6); t=time.time()
    for q in range(steps):
        w,x,y=next(g); l=torch.nn.functional.cross_entropy(net(w,x).reshape(-1,6),y.reshape(-1),ignore_index=T.NOBODY); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
        if q%50==49: print(k,q+1,round(l.item(),3),round(time.time()-t),"s",flush=True)
    net.eval(); torch.save(net.state_dict(),OUT/f"{name}_{k}.pt"); out={}
    for n,r in te.items(): a=[score(net,r,True,EAR=w) for w in(0,.2,.5)]; out[n]=(*before[n],*[x[0] for x in a],score(net,r,False)[0],a[1][1])
    pickle.dump(out,open(OUT/f"{name}_{k}.pkl","wb")); print(k,"done",{n:[round(100*x) for x in v[:-1]] for n,v in out.items()})
