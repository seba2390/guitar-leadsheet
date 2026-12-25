"""How far do made-up notes carry? Trained on them (and on GuitarSet or not), tested on GuitarSet and on songs. zero.py SONGS"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,glob,time,numpy as np,torch
import many as A,st
def made(files):
    d=[np.load(f) for f in files]; c=lambda k:np.concatenate([x[k] for x in d]); m,op=c("pitch"),c("open"); D={k:torch.from_numpy(c(k)) for k in("P","M","O","near")}; fr=m[:,None]-op; D.update(midi=torch.from_numpy(m).long(),fret=torch.from_numpy(fr).long(),string=torch.from_numpy(c("string")).long()); return D,dict(n=c("n"),kind=c("kind"))
if __name__=="__main__":
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 3); S,s=made(sorted(glob.glob("synth_*.npz"))); G,g=A.load(); D,d=st.songs(sys.argv[1]); y,n,K=d["string"],d["n"],st.kind(d["program"]); gn=np.flatnonzero(g["n"]<=3); song=lambda a,q:np.mean([a[q&(d["song"]==x)].mean() for x in np.unique(d["song"][q]) if (q&(d["song"]==x)).sum()>=10])*100
    for nm,sound,both in(("pitch, made up",False,False),("made up",True,False),("made up + GuitarSet",True,True)):
        t=time.time(); f=f"zero_{nm.replace(' ','_')}.pt"; E=S; w=np.ones(len(S["midi"]))/len(S["midi"])
        if both: E={k:torch.cat([S[k],G[k][gn]]) for k in S}; w=np.r_[w*.7,np.ones(len(gn))/len(gn)*.3]
        net=A.fit(E,np.arange(len(w)),sound,4000 if sound else 1000,w=w); torch.save(net.state_dict(),f); q=A.logp(net,D,np.arange(len(y))).argmax(1)==y
        h=A.logp(net,G,gn).argmax(1)==g["string"][gn] if not both else None
        print(f"{nm}: GuitarSet 1/2/3 at once",[round(100*h[g['n'][gn]==k].mean(),1) for k in(1,2,3)] if h is not None else "-","| songs 1/2/3",[round(song(q,n==k),1) for k in(1,2,3)],"|",{k:round(song(q,K==k),1) for k in np.unique(K)},round(time.time()-t),"s",flush=True)
