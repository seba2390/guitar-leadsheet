"""Songs: which network hears the string best, on artists it never heard? st.py JOB JOBS | st.py show"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,time,hashlib,numpy as np,torch
from pathlib import Path
import many as A
OUT=Path(os.environ.get("ST_OUT","st")); OUT.mkdir(exist_ok=True); SONGS=os.environ.get("ST_SONGS","songs.npz"); MOST=int(os.environ.get("MOST","3")); MADE=os.environ.get("ST_MADE","synth_[12].npz"); THREADS=int(os.environ.get("ST_THREADS","1"))
fold=lambda a:int(hashlib.md5(a.encode()).hexdigest(),16)%5
def kind(p): return np.where(p==24,"nylon",np.where(p==25,"steel",np.where((p==26)|(p==27)|(p==28),"clean",np.where(p==29,"overdriven",np.where(p==30,"distorted","other")))))
def songs(f=SONGS):
    d=np.load(f,allow_pickle=False); d={k:d[k] for k in d.files}; m,cap=d["pitch"],d["capo"]; op=d["tuning"]; fr=m[:,None]-op; fr=np.where(fr<cap[:,None],-12,fr)
    D={k:torch.from_numpy(d[k]) for k in("P","M","O","near")}; D.update(midi=torch.from_numpy(m).long(),fret=torch.from_numpy(fr).long(),string=torch.from_numpy(d["string"]).long()); return D,d
def fair(d,ix):
    """how often each clip is drawn: no artist, string, sound or number of notes drowns the others"""
    w=np.ones(len(ix)); key=[np.char.add(d["song"][ix].astype(str),d["string"][ix].astype(str)),d["string"][ix],d["artist"][ix],kind(d["program"][ix]),d["n"][ix]]
    for k,e in zip(key,(.5,.5,.4,.3,.3)): u,j,c=np.unique(k,return_inverse=True,return_counts=True); w*=(1/c[j])**e
    return w/w.sum()
JOBS=[(k,f) for k in os.environ.get("ST_KINDS","pitch,songs,both,all").split(",") for f in range(5)]
PRE=os.environ.get("ST_PRE","zero_made_up_+_GuitarSet.pt"); STEPS=int(os.environ.get("ST_STEPS","3500"))
def mixed(D,G,gn):
    import glob,zero
    S,_=zero.made(sorted(glob.glob(MADE))); return {q:torch.cat([D[q],G[q][gn],S[q]]) for q in D},len(gn),len(S["midi"])
def pre():
    """the network before it hears any song: made-up notes and GuitarSet"""
    torch.set_num_threads(THREADS); D,_=songs(); G,g=A.load(); gn=np.flatnonzero(g["n"]<=MOST); E,b,c=mixed({k:v[:0] for k,v in D.items()},G,gn); w=np.r_[np.full(b,.3/b),np.full(c,.7/c)]; t=time.time(); net=A.fit(E,np.arange(b+c),True,int(os.environ.get("PRE_STEPS","8000")),w=w); torch.save(net.state_dict(),PRE); print("pre",b,c,round(time.time()-t),"s")
def job(j,J):
    E0=None
    torch.set_num_threads(THREADS); D,d=songs(); G,g=A.load(); fo=np.array([fold(a) for a in d["artist"]]); n=d["n"]; gn=np.flatnonzero(g["n"]<=MOST)
    if not (OUT/"gset.npy").exists() and j==0 and MOST==3:
        net=A.fit(G,gn,True,3000,w=1/np.sqrt(np.bincount(g["n"][gn])[g["n"][gn]])); torch.save(net.state_dict(),OUT/"gset.pt"); np.save(OUT/"gset.npy",A.logp(net,D,np.arange(len(n)))); print("gset",flush=True)
    for k,f in JOBS[j::J]:
        o=OUT/f"{k.replace(' ','_')}_{f}.npy"
        if o.exists(): continue
        t=time.time(); sel=n<=MOST; tr=np.flatnonzero((fo!=f)&sel); te=np.flatnonzero(fo==f)
        if k=="both":
            gs=gn
            E={q:torch.cat([D[q][tr],G[q][gs]]) for q in D}; w=np.r_[fair(d,tr)*.65,np.ones(len(gs))/len(gs)*.35]; ix=np.arange(len(tr)+len(gs))
        elif k in("all","all b"):  # made-up notes, GuitarSet and songs, from a network that knows the first two
            if E0 is None: E0=mixed(D,G,gn)
            E,b,c=E0; a=len(n); w=np.zeros(a+b+c); w[tr]=fair(d,tr)*.55; w[a:a+b]=.15/b; w[a+b:]=.3/c; ix=np.arange(a+b+c)
        else: E,ix,w=D,tr,fair(d,tr)
        start=None
        if k in("all","all b"): start=A.Net(True); start.load_state_dict(torch.load(PRE))
        net=A.fit(E,ix,k!="pitch",{"pitch":1200,"songs":3000,"both":3500,"all":STEPS,"all b":STEPS}.get(k,2000),w=w,smooth=.1,seed=f+100*(k=="all b"),net=start,lr=1e-3 if start else 2e-3); np.save(o,A.logp(net,D,te)); torch.save(net.state_dict(),o.with_suffix(".pt")); print(k,f,len(tr),round(time.time()-t),"s",flush=True)
def show():
    D,d=songs(); y=d["string"]; fo=np.array([fold(a) for a in d["artist"]]); n=d["n"]; L={}
    if (OUT/"gset.npy").exists(): L["GuitarSet only"]=np.load(OUT/"gset.npy")
    if Path(PRE).exists(): z=A.Net(True); z.load_state_dict(torch.load(PRE)); L["no songs"]=A.logp(z.eval(),D,np.arange(len(y)))
    for k in dict.fromkeys(k for k,_ in JOBS):
        F=[OUT/f"{k.replace(' ','_')}_{f}.npy" for f in range(5)]
        if all(f.exists() for f in F):
            x=np.zeros((len(y),6))
            for i,f in enumerate(F): x[fo==i]=np.load(f)
            L[k]=x
    def m(a,sel):
        """mean over songs with 15 notes or more of the kind"""
        v=[a[sel&(d["song"]==s)].mean() for s in np.unique(d["song"][sel]) if (sel&(d["song"]==s)).sum()>=15]; return 100*np.mean(v) if v else np.nan
    print(len(y),"clips",len(set(d["song"])),"songs"); al=np.ones(len(y),bool); K=kind(d["program"]); rows=[(f"{k} at once",n==k) for k in range(1,MOST+1)]+[(f"one, {k}",(n==1)&(K==k)) for k in np.unique(K)]+[(f"one, {'EADGBe'[s]} string",(n==1)&(y==s)) for s in range(6)]+[(f"one, frets {a}-{b-1}",(n==1)&(d["fret"]>=a)&(d["fret"]<b)) for a,b in((0,1),(1,5),(5,9),(9,20))]
    print(" "*26+"".join(f"{k[:14]:>16s}" for k in L))
    for q,sel in rows: print(f"{q:20s}{sel.sum():6d}"+"".join(f"{m(x.argmax(1)==y,sel):16.1f}" for x in L.values()))
if __name__=="__main__": pre() if sys.argv[1]=="pre" else show() if sys.argv[1]=="show" else job(int(sys.argv[1]),int(sys.argv[2]))
