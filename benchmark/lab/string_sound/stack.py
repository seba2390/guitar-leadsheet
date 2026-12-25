"""mixer.py with more to weigh: besides the engine and the string network, the passage layer that learned from SynthTab (lots.py),
the hand layer (handlayer.py) and how well the stretch of the overtones fits the song's other notes on that string (inputs.py).
stack.py fit | stack.py mix SOUND PITCH"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,numpy as np,torch
from pathlib import Path
from multiprocessing import get_context
import mixer as M
from mixer import F,BAD,lsm,fold
from final import D
SEEN={"passage":"mixed_lots{t}_every_then_songs","passage, tabs only":"mixed_lots{t}_every_tabs_only","hand":"mixed_hand_every_sound_only"}; TAG=os.environ.get("TAG","_stick")
def fit(k):
    import inputs as I
    f=F/f"{k}.npz"
    if not (F/f"{k}.every.npy").exists(): return
    torch.set_num_threads(1); d=np.load(f); op=np.broadcast_to(d["strings"],(len(d["pitch"]),6)); X=I.parts(d["P"],d["O"],d["pitch"],op,np.zeros(len(op),int),np.exp(np.load(F/f"{k}.every.npy"))); a=6*I.OPENB; np.save(F/f"{k}.fit.npy",X[:,a:a+7])
def feats(a):
    k,s,p,L=a; per,glob,ok,y=M.feats(k,s,p,D); m=lambda x:np.where(ok,np.maximum(x-np.where(ok,x,-99).max(1,keepdims=True),BAD),BAD); q=np.load(F/f"{k}.fit.npy").astype(np.float32); f=np.where(ok,q[:,:6],0); so=M.over_song(D[k]["pitch"],f)
    return np.concatenate([per,np.stack([m(L[n]) for n in SEEN]+[f,so],2)],2).astype(np.float32),np.c_[glob,q[:,6]].astype(np.float32),ok,y
B=11; SETS={"as before":list(range(B)),"+ stretch":[*range(B),B+3,B+4],"+ passage":[*range(B),B],"+ passage, hand":[*range(B),B,B+1,B+2],"everything":list(range(B+5))}
# mixer.feats has the twelfth column of string numbers (six ones); the new ones come after those
if __name__=="__main__":
    ks=[k for k in sorted(D) if (F/f"{k}.every.npy").exists()]
    with get_context("fork").Pool(5) as pool:
        if sys.argv[1]=="fit": pool.map(fit,ks,chunksize=1); sys.exit()
        from passage import report
        s,p=sys.argv[2:4]; L={n:np.load(F/(f.format(t=TAG)+".npy"),allow_pickle=True).item() for n,f in SEEN.items()}; X=dict(zip(ks,pool.map(feats,[(k,s,p,{n:L[n][k] for n in L}) for k in ks]))); art={k:D[k]["artist"] for k in ks}; W=X[ks[0]][0].shape[2]; shift=W-5-B; fix=lambda c:c if c<B else c+shift
        for nm,sel in SETS.items():
            O={}
            for z in pool.map(M.run,[(f,X,art,[fix(c) for c in sel],sd) for sd in range(2) for f in range(5)],chunksize=1):
                for k,v in z.items(): O[k]=O.get(k,0)+v/2
            np.save(F/f"mixed_stack_{nm.replace(' ','_')}.npy",O,allow_pickle=True); report(O,ks,pool,nm)
