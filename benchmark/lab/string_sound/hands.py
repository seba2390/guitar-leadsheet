"""The wrong notes are one string off, all through a passage: the network takes the hand to be lower on the neck than it is.
So the notes of a passage decide together where the hand is: a hidden Markov model over the hand's place, which hears each
note's strings from the engine's fingering network and from the sound. hands.py SOUND PITCH"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,itertools,numpy as np
from pathlib import Path
from final import D,one,Pool
import st
F=Path("full"); PL=np.arange(1,18)
def lse(x,a): m=x.max(a,keepdims=True); return np.squeeze(m,a)+np.log(np.exp(x-m).sum(a))
def read(k,S,move,stay,loose):
    """S: notes x 6, how likely each string is on its own (log). -> the same, once the passage has had its say"""
    d=D[k]; t=d["start"]; fr=d["pitch"][:,None]-np.array(d["strings"]); ok=(fr>=0)&(fr<=19); S=np.where(ok,S,-60.); g=np.cumsum(np.diff(t,prepend=t[0])>.03); n=g[-1]+1; when=t[np.r_[0,np.flatnonzero(np.diff(g))+1]]
    off=np.maximum(PL[:,None,None]-fr[None],0)+np.maximum(fr[None]-PL[:,None,None]-3,0); pen=np.where(fr[None]==0,.3,np.minimum(loose*off,6.)); J=S[None]-pen; e=lse(J,2)     # place x note
    E=np.zeros((n,len(PL))); np.add.at(E,g,e.T); dist=np.abs(PL[:,None]-PL[None]); A=np.zeros((n,len(PL))); B=np.zeros((n,len(PL))); A[0]=E[0]; T=[]
    for i in range(1,n):
        gap=when[i]-when[i-1]; q=-move*np.minimum(dist,8)/(1+max(gap-.25,0)*2)-stay*(dist>0)/(1+max(gap-.25,0)*2); q=q-lse(q,1)[:,None]; T.append(q); A[i]=E[i]+lse(A[i-1][:,None]+q,0); A[i]-=A[i].max()
    for i in range(n-2,-1,-1): B[i]=lse(T[i]+E[i+1][None]+B[i+1][None],1); B[i]-=B[i].max()
    P=(A+B)[g].T-e  # what everything but the note itself says of the hand
    r=lse(P[:,:,None]+J,0); return np.where(ok,r-lse(np.where(ok,r,-60.),1)[:,None],-60.)
def job(a):
    k,h,p,w,habit,mv,sty,lo,mix=a; c=-np.minimum(D[k]["cost"],60.); s=h-habit*p; S=(c-c.max(1,keepdims=True))*w[0]+(s-s.max(1,keepdims=True))*w[1]; r=read(k,S,mv,sty,lo); return one((k,np.minimum(-((1-mix)*S+mix*r),60.)))
if __name__=="__main__":
    s,pl=sys.argv[1:3]; ks=[k for k in sorted(D) if (F/f"{k}.{s}.npy").exists()]; H={k:np.load(F/f"{k}.{s}.npy") for k in ks}; Q={k:np.load(F/f"{k}.{pl}.npy") for k in ks}
    with Pool(int(os.environ.get("JOBS","8"))) as p:
        base=100*np.array(p.map(one,[(k,np.minimum(D[k]["cost"],60.)) for k in ks])); low=base[:,1]<70; print(f"{len(ks)} songs; the engine with the rules {base[:,2].mean():.2f}",flush=True); G=[]
        def go(name,w,habit,mv,sty,lo,mix):
            r=100*np.array(p.map(job,[(k,H[k],Q[k],w,habit,mv,sty,lo,mix) for k in ks]))[:,2]; e=r-base[:,1]; G.append((r.mean(),name,r)); print(f"{r.mean():.2f}  {name:58s} up {(e>.5).sum()} down {(e<-.5).sum()} (more than 3: {(e<-3).sum()})  songs under 70%: {r[low].mean():.1f}  worst {e.min():.1f}",flush=True)
        for w,habit in(((1,0),0),((1,.5),0),((1,.5),.5),((1,1),.5),((1,1),1)):
            go(f"no hand, engine {w[0]} sound {w[1]} habit -{habit}",w,habit,.5,1,1,0.)
            for mv,sty,lo in((.3,1.,.7),(.5,2.,1.),(.3,3.,1.5)): go(f"hand ({mv},{sty},{lo}), engine {w[0]} sound {w[1]} habit -{habit}",w,habit,mv,sty,lo,1.)
        # picked on four folds, scored on the fifth
        fo=np.array([st.fold(D[k]["artist"]) for k in ks]); v=np.zeros(len(ks)); 
        for f in range(5): b=max(G,key=lambda g:g[2][fo!=f].mean()); v[fo==f]=b[2][fo==f]
        e=v-base[:,1]; print(f"picked without the fold it is scored on: {v.mean():.2f} up {(e>.5).sum()} down {(e<-.5).sum()}")
