"""Every note of the main guitar of the train songs, clear or not: what a network that never heard the artist makes of it.
full.py cut | full.py hear NAME | full.py mix NAME: with what the engine's fingering network says (d.pkl, notes as in the tab)"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,pickle,numpy as np
from pathlib import Path
from multiprocessing import Pool
B=Path.home()/"leadsheet-bench/strings"; sys.path.insert(0,str(B/"repo"))
from clips import clip,attack,SR,salience,spec,LONG,_l
from many import over,near
D=pickle.load(open("d.pkl","rb")); F=Path("full"); F.mkdir(exist_ok=True); TAG=os.environ.get("TAG","")
def cut(k):
    import soundfile as sf
    d=D[k]; g=B/"stems"/f"{k}.pkl"; f=B/"stems"/f"{k}.flac"
    if (F/f"{k}.npz").exists() or not (g.exists() and f.exists()): return
    G=pickle.load(open(g,"rb"))
    if G["score"]<.5 or G["tight"]<.35: return
    y,_=sf.read(f,dtype="float32"); by=d["open"][2]-d["strings"][2]; at=lambda t:np.interp(t,G["tab"],G["audio"]); a,z=at(d["start"]),at(d["end"]); p=d["pitch"]+by; out=[]
    for i in range(len(p)):
        o=np.minimum(z,min(max(z[i],a[i]+.05),a[i]+.15))-np.maximum(a,a[i]-.03); w=sorted({int(q) for q in p[(o>.03)&(p!=p[i])]})
        t,r=attack(y,a[i],p[i]); P,M,q=clip(y,t,p[i]); S=spec(y,t+.12,LONG,_l); al=np.arange(36,89); free=~np.isin(al,[p[i],*w]); rel=float(salience(S,np.array([p[i]]))[0]/(salience(S,al)[free].max()+1e-9)); out.append((P,M,over(p[i],w),near(p[i],w),len(w)+1,r,rel,q["share"],q["level"],q["off"]))
    np.savez(F/f"{k}.npz",pitch=p,strings=np.array(d["strings"])+by,**{n:np.stack([o[j] for o in out]) if j<4 else np.array([o[j] for o in out]) for j,n in enumerate(("P","M","O","near","n","rise","rel","share","level","off"))})
def hear(a):
    import torch,many as A,st
    k,name=a; torch.set_num_threads(1); f=F/f"{k}.npz"
    if not f.exists(): return
    d=np.load(f); w=Path(name+".pt") if name.startswith("zero") else st.OUT/(name.replace(" ","_")+f"_{st.fold(D[k]['artist'])}.pt" if name!="gset" else "gset.pt"); net=A.Net("pitch" not in name); net.load_state_dict(torch.load(w)); net.eval(); fr=d["pitch"][:,None]-d["strings"]
    E={q:torch.from_numpy(d[q]) for q in("P","M","O","near")}; E.update(midi=torch.from_numpy(d["pitch"]).long(),fret=torch.from_numpy(fr).long()); np.save(F/f"{k}.{TAG}{name}.npy",A.logp(net,E,np.arange(len(fr))))
def mix(name,plain="pitch"):
    sys.path.insert(0,str(B/"repo")); 
    H={k:(np.load(F/f"{k}.{name}.npy"),np.load(F/f"{k}.{plain}.npy"),{q:v for q,v in np.load(F/f"{k}.npz").items() if q in("n","rise","rel","share","level")}) for k in D if (F/f"{k}.{name}.npy").exists() and (F/f"{k}.{plain}.npy").exists()}
    from leadsheet.guitar.fingering import over_song
    def score(use):
        v=[]
        for k,(h,p,q) in H.items(): d=D[k]; v.append((use(d,h,p,q).argmin(1)==d["string"]).mean())
        return 100*np.array(v)
    bad=lambda d:np.where((d["pitch"][:,None]-np.array(d["strings"])<0)|(d["pitch"][:,None]-np.array(d["strings"])>19),99,0)
    sure=lambda q:((q["rel"]>.8)&(q["rise"]>2))[:,None]
    base=score(lambda d,h,p,q:d["cost"]+bad(d)); print(len(H),"songs; the engine's fingering alone %.1f; the sound alone %.1f; pitch alone %.1f"%(base.mean(),score(lambda d,h,p,q:-h+bad(d)).mean(),score(lambda d,h,p,q:-p+bad(d)).mean()))
    a=score(lambda d,h,p,q:d["cost"]+(h.max(1,keepdims=True)*0+p-h)+bad(d)); print("  by song, fingering -> with the sound: "+", ".join(f"{k} {x:.0f}->{y:.0f}" for k,x,y in zip(H,base,a)))
    print("the sound, averaged over the song for each pitch: %.1f"%score(lambda d,h,p,q:-h-over_song(d["pitch"],h)+bad(d)).mean())
    for nm,f in(("sound",lambda h,p:-h),("sound against pitch",lambda h,p:p-h)):
        for only in(False,True):
            for song in(0,1,3):
                r=[]
                for w in(.25,.5,1,2,4):
                    def use(d,h,p,q):
                        x=f(h,p)*(sure(q) if only else 1); return d["cost"]+w*(x+song*over_song(d["pitch"],x))+bad(d)
                    s=score(use); r.append("%.1f (%d up %d down)"%(s.mean(),(s>base+.5).sum(),(s<base-.5).sum()))
                print(f"{nm}{', clear notes only' if only else ''}, song x{song}: "+"  ".join(r))
if __name__=="__main__":
    if sys.argv[1]=="mix": mix(*sys.argv[2:])
    else:
        with Pool(12) as p: p.map(cut,sorted(D),chunksize=1) if sys.argv[1]=="cut" else p.map(hear,[(k,sys.argv[2]) for k in sorted(D)])
