"""The networks of the fifth round (st9/) on every note of the 100 train songs: full/<song>.n9<KIND>.npy. full5.py KIND [FIRST GUESS]"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,numpy as np,torch,inputs as I,many as A,st
from pathlib import Path
from multiprocessing import Pool
from full import D,F
def one(a):
    k,kind,first=a; torch.set_num_threads(1); f=F/f"{k}.npz"
    if not f.exists() or not (F/f"{k}.{first}.npy").exists(): return
    d=np.load(f); fr=d["pitch"][:,None]-d["strings"]; op=np.broadcast_to(d["strings"],fr.shape); X=I.parts(d["P"],d["O"],d["pitch"],op,np.zeros(len(fr),int),np.exp(np.load(F/f"{k}.{first}.npy"))); E={q:torch.from_numpy(d[q]) for q in("P","M","O","near")}; E.update(midi=torch.from_numpy(d["pitch"]).long(),fret=torch.from_numpy(fr).long(),X=torch.from_numpy(X)); A.KEYS=(*A.KEYS[:6],"X")
    net=I.More(kind.replace("even_","")); net.load_state_dict(torch.load(f"st9/{kind}_{st.fold(D[k]['artist'])}.pt")); np.save(F/f"{k}.n9{kind}.npy",A.logp(net.eval(),E,np.arange(len(fr))))
if __name__=="__main__":
    with Pool(int(os.environ.get("JOBS","5"))) as p: p.map(one,[(k,sys.argv[1],sys.argv[2] if len(sys.argv)>2 else "n6all") for k in sorted(D)],chunksize=1)
