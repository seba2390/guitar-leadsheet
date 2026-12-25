"""Fourth round: the network of the second (st6/all_*.pt) with one thing changed at a time, on artists it never heard.
'even': a pitch is drawn as often from each string it can be played on, so that the pitch alone says nothing about the string.
'more': the clips of the newly added train songs too (add NEW.npz made them). fourth.py KIND JOB JOBS | add NEW.npz ID... | show"""
import os
[os.environ.setdefault(*x) for x in dict(MOST="6",ST_SONGS="songs6.npz",ST_OUT="st8",ST_MADE="synth6_*.npz",NET_CH="48",NET_HID="256",ST_PRE="st6/pre.pt").items()]
import sys,time,numpy as np,torch
from pathlib import Path
O=Path("st8"); O.mkdir(exist_ok=True); MOST_OFTEN=10.
def even(w,pitch,string):
    """the weights, with each pitch's share the same and spread evenly over its strings; no clip more than MOST_OFTEN times as often as before"""
    c=np.asarray(pitch)*8+np.asarray(string); u,j=np.unique(c,return_inverse=True); W=np.bincount(j,w); p=u//8; T=np.array([W[p==q].sum()/((p==q)&(W>0)).sum() for q in p]); f=np.minimum(T/np.maximum(W,1e-12),MOST_OFTEN); x=w*f[j]; return x*w.sum()/x.sum()
def add(out,ids):
    import songs as S
    by={s.id:s for s in S.catalog.train_songs()}
    with S.Pool(4) as p: R=[r for r in p.imap(S.one,[by[i] for i in ids]) if r]
    X=[(i,by[i].artist,by[i].genre,*o) for i,_,L in R for o in L]
    np.savez(out,song=np.array([x[0] for x in X]),artist=np.array([x[1] for x in X]),genre=np.array([x[2] for x in X]),**{q:np.stack([x[j] for x in X]) if j<7 else np.array([x[j] for x in X]) for j,q in enumerate(S.NAMES,3)})
    print(len(X),"clips; by string EADGBe",np.bincount([x[8] for x in X],minlength=6),"at fret 10+",sum(x[9]>=10 for x in X)); [print("  %-46s fit %5.1f tight %4.2f kept %5d of %5d"%(i,f["score"],f["tight"],len(o),f["why"].get("notes",0)),f["why"]) for i,f,o in R]
def job(kind,j,J):
    import many as A,st
    torch.set_num_threads(int(os.environ.get("ST_THREADS","4"))); D,d=st.songs(); d={k:d[k] for k in("song","string","artist","program","n","pitch")}
    if "more" in kind:
        N,n=st.songs("new6.npz"); D={k:torch.cat([D[k],N[k]]) for k in D}; d={k:np.concatenate([d[k],n[k]]) for k in d}
    G,g=A.load(); fo=np.array([st.fold(a) for a in d["artist"]]); E,b,c=st.mixed(D,G,np.flatnonzero(g["n"]<=6)); a=len(d["n"]); m,s=E["midi"].numpy(),E["string"].numpy()
    for f in range(5)[j::J]:
        o=O/f"{kind}_{f}.npy"
        if o.exists(): continue
        t=time.time(); tr=np.flatnonzero(fo!=f); w=np.zeros(a+b+c); w[tr]=st.fair(d,tr)*.55; w[a:a+b]=.15/b; w[a+b:]=.3/c
        if "even" in kind:
            for i in(tr,np.arange(a,a+b),np.arange(a+b,a+b+c)): w[i]=even(w[i],m[i],s[i])
        net=A.Net(True); net.load_state_dict(torch.load(st.PRE)); net=A.fit(E,np.arange(a+b+c),True,5000,w=w,smooth=.1,seed=f,net=net,lr=1e-3); torch.save(net.state_dict(),o.with_suffix(".pt")); np.save(o,A.logp(net,D,np.flatnonzero((fo==f)&(np.arange(a)<52974)))); print(kind,f,len(tr),round(time.time()-t),"s",flush=True)
def show():
    import st
    d=np.load("songs6.npz",allow_pickle=True); y,n,so,fr=(d[k] for k in("string","n","song","fret")); fo=np.array([st.fold(a) for a in d["artist"]]); L={"today's":"st6/all"}|{k:f"st8/{k}" for k in("even","more","even_more") if all((O/f"{k}_{f}.npy").exists() for f in range(5))}; m=lambda r,q:100*np.mean([r[q&(so==s)].mean() for s in np.unique(so) if (q&(so==s)).sum()>=15])
    for k,p in L.items():
        z=np.zeros((len(y),6))
        for f in range(5): z[fo==f]=np.load(f"{p}_{f}.npy")
        r=z.argmax(1)==y; print(f"{k:10s} all {m(r,n>0):.1f}  at once "+" ".join(f"{q}: {m(r,n==q):.1f}" for q in range(1,7))+"  frets "+" ".join(f"{a}-{b-1}: {m(r,(fr>=a)&(fr<b)):.1f}" for a,b in((0,5),(5,8),(8,10),(10,20))))
if __name__=="__main__": show() if sys.argv[1]=="show" else add(sys.argv[2],sys.argv[3:]) if sys.argv[1]=="add" else job(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
