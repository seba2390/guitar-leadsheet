"""Many ears weighed: every string network by itself, its opinion averaged over a note's repeats in the song, both with and without
its habit for a pitch, next to the engine. stack2.py NAME SOUND... (full/<song>.SOUND.npy)"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,numpy as np,torch
from multiprocessing import get_context
import mixer as M
from mixer import F,BAD,lsm,fold
from final import D
def feats(a):
    k,S=a; per,glob,ok,y=M.feats(k,"every","n6pitch",D); p=np.load(F/f"{k}.n6pitch.npy"); q=np.load(F/f"{k}.fit.npy").astype(np.float32); z=np.load(F/f"{k}.npz"); pit=D[k]["pitch"]; m=lambda x:np.where(ok,np.maximum(x-np.where(ok,x,-99).max(1,keepdims=True),BAD),BAD); w=(np.clip(z["rel"],.05,1.5)*np.clip(z["rise"],1,10))[:,None]; u,j=np.unique(pit,return_inverse=True)
    def again(x): c=np.where(ok,np.clip(x,-9,9),0); T=np.zeros((len(u),6)); W=np.zeros((len(u),1)); np.add.at(T,j,c*w); np.add.at(W,j,w); return (T/W)[j]
    cols=[per[...,i] for i in range(12)]+[np.where(ok,q[:,:6],0),again(q[:,:6])]
    for s in S: h=lsm(np.where(ok,np.load(F/f"{k}.{s}.npy"),-60)); d=np.where(ok,h-p,0); cols+=[m(h),m(again(h)),m(d),m(again(d))]
    n=np.log1p(np.bincount(j)[j])/5; return np.stack(cols,2).astype(np.float32),np.c_[glob,q[:,6],n].astype(np.float32),ok,y
if __name__=="__main__":
    name,*S=sys.argv[1:]; ks=[k for k in sorted(D) if all((F/f"{k}.{s}.npy").exists() for s in(*S,"fit","every"))]; art={k:D[k]["artist"] for k in ks}
    with get_context("fork").Pool(int(os.environ.get("JOBS","5"))) as pool:
        from passage import report
        X=dict(zip(ks,pool.map(feats,[(k,S) for k in ks]))); W=X[ks[0]][0].shape[2]; sel=[i for i in range(W) if i!=11]; O={}
        for z in pool.map(M.run,[(f,X,art,sel,sd) for sd in range(int(os.environ.get("SEEDS","2"))) for f in range(5)],chunksize=1):
            for k,v in z.items(): O[k]=O.get(k,0)+v/int(os.environ.get("SEEDS","2"))
        np.save(F/f"mixed_{name}.npy",O,allow_pickle=True); report(O,ks,pool,name)
