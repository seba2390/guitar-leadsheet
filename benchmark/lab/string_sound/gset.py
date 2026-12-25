"""GuitarSet: every note that sounds alone, with the string the pickup heard it on."""
import os
os.environ["OMP_NUM_THREADS"]="1"
import json,sys,numpy as np,soundfile as sf
from pathlib import Path
from multiprocessing import Pool
from clips import clip,SR
R=Path.home()/"leadsheet-bench/repo/bench/data/guitarset/tracks"
def one(d):
    y,sr=sf.read(d/"audio.wav",dtype="float32",always_2d=True); y=y.mean(1); assert sr==SR
    N=[n for n in json.loads((d/"truth.json").read_text())["notes"] if n["end"]-n["start"]>.06]; a=np.array([n["start"] for n in N]); z=np.array([n["end"] for n in N]); out=[]
    for i,n in enumerate(N):
        t,e=n["start"],min(n["end"],n["start"]+.15); o=np.minimum(z,e)-np.maximum(a,t-.02); o[i]=0
        if (o>.04).any() or not 0<=n["fret"]<=19: continue
        P,M,k=clip(y,t,n["pitch"]); out.append((P,M,n["pitch"],n["string"],n["fret"],t,n["end"]-t,k["off"],k["rank"],k["share"],k["level"],k["margin"]))
    return d.name,out
if __name__=="__main__":
    with Pool(14) as p: R_=p.map(one,sorted(R.iterdir()),chunksize=4)
    X=[(n,*o) for n,L in R_ for o in L]; print(len(X),"notes alone")
    np.savez("gset.npz",song=np.array([x[0] for x in X]),P=np.stack([x[1] for x in X]),M=np.stack([x[2] for x in X]),**{q:np.array([x[i] for x in X]) for i,q in enumerate(("pitch","string","fret","t","dur","off","rank","share","level","margin"),3)})
