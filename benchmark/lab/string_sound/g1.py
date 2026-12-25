"""GuitarSet: can the sound tell the string, for a player and guitar never heard? One player left out at a time."""
import sys,os,numpy as np,torch
from multiprocessing import get_context
import net as N
def load():
    d=np.load("gset.npz"); keep=(d["rank"]<=2)&(d["share"]>.5); print("kept",keep.sum(),"of",len(keep)); S=np.array([40,45,50,55,59,64]); m=d["pitch"][keep]
    D=dict(P=torch.from_numpy(d["P"][keep]),M=torch.from_numpy(d["M"][keep]),midi=torch.from_numpy(m).long(),fret=torch.from_numpy(m[:,None]-S).long(),string=torch.from_numpy(d["string"][keep]).long()); return D,np.array([s[:2] for s in d["song"][keep]]),d["fret"][keep]
def job(a):
    pl,sound=a; torch.set_num_threads(1); D,who,_=load(); tr,te=np.flatnonzero(who!=pl),np.flatnonzero(who==pl); return pl,sound,te,N.prob(N.fit(D,tr,sound,1000 if sound else 600),D,te).numpy()
if __name__=="__main__":
    D,who,fr=load(); y=D["string"].numpy(); X={True:np.zeros((len(y),6)),False:np.zeros((len(y),6))}
    with get_context("spawn").Pool(6) as p:
        for pl,s,te,q in p.imap_unordered(job,[(a,s) for s in(True,False) for a in sorted(set(who))]): X[s][te]=q
    np.savez("g1.npz",sound=X[True],pitch=X[False]); a={s:X[s].argmax(1)==y for s in X}
    print("right string: with sound %.1f, from the pitch only %.1f"%(100*a[True].mean(),100*a[False].mean()))
    for p in sorted(set(who)): print(" player",p,(who==p).sum(),"notes: sound %.0f, pitch %.0f"%(100*a[True][who==p].mean(),100*a[False][who==p].mean()))
    for l,h in((0,1),(1,5),(5,10),(10,20)): q=(fr>=l)&(fr<h); print(f" frets {l}-{h-1}",q.sum(),"sound %.0f, pitch %.0f"%(100*a[True][q].mean(),100*a[False][q].mean()))
    for s in range(6): q=y==s; print(" string","EADGBe"[s],q.sum(),"sound %.0f, pitch %.0f"%(100*a[True][q].mean(),100*a[False][q].mean()))
