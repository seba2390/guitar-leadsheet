"""Fifth round: the same clips, prepared so that what tells the strings apart lies open. Three transforms, each a group of extra inputs:
  drift  how far the overtones stretch. For every amount of stretch, how much of the picture lies on that curve; then moved by the
         fret, so that it reads as the stretch of the open string, which is the same all along a string: one row for each string the
         note could be on. And how well each row fits what the song's other notes say of that string
  eq     the loudness of the overtones without the guitar, amplifier and room: what the song's notes have in common at each frequency is taken off
  same   the note against the song's other notes of the same pitch: what differs can only be the string and the way it is played
inputs.py make | inputs.py job KIND JOB JOBS | inputs.py show    (KIND: groups joined by +)"""
import os
os.environ.update(MOST="6",ST_SONGS="songs6.npz",ST_OUT="st9",ST_MADE="synth6_*.npz",NET_CH="48",NET_HID="256",ST_PRE="st6/pre.pt")
import sys,time,glob,numpy as np,torch
from pathlib import Path
from torch import nn
import many as A
O=Path("st9"); O.mkdir(exist_ok=True); CENTS=np.arange(-40,81,6.); K=np.arange(1,25)
BIN=28; OPENB=16; BETA=6e-6*2**(np.arange(BIN)/3); SHIFT=np.arange(-16,17,4.)
GROUPS=dict(drift=(0,6*OPENB+6+1),eq=(6*OPENB+7,192+24),same=(6*OPENB+7+216,193)); DIM=6*OPENB+7+216+193
def stretch(P7,Ov):
    """(rows x BIN: how much of the picture lies where the overtones of a string that stretches so much would)"""
    top=P7.max(2,keepdims=True); W=np.exp((P7-top)*80/6)*np.clip(top-.25,0,.5)*(1-np.clip(Ov,0,1)); c=600*np.log2(1+BETA[:,None]*K**2); out=np.full((len(P7),BIN),-1,np.float32)
    for d in SHIFT:
        x=(c+d-CENTS[0])/6; i=np.floor(x).astype(int); w=x-i; ok=(i>=0)&(i<20); i=np.clip(i,0,19); k=K-1; v=(W[:,k,i]*(1-w)+W[:,k,i+1]*w)*ok; miss=W.mean(2)[:,None,:]*(~ok); out=np.maximum(out,(v+miss).sum(2))
    return out/(np.clip(top[...,0]-.25,0,.5).sum(1)[:,None]+.3)
def parts(P,Ov,pitch,opens,group,post=None):
    """the extra inputs of each note. group: the notes of one recording share a number, -1: a note without a recording; post: how likely
    today's network, that never heard the artist, finds each string: it says which of the song's notes a string is known by"""
    P,Ov=np.asarray(P,np.float32),np.asarray(Ov,np.float32); n=len(P); X=np.zeros((n,DIM),np.float16); C=np.concatenate([stretch(P[i:i+4000,7],Ov[i:i+4000]) for i in range(0,n,4000)]); sure=C.max(1)-C.mean(1); C=(C-C.mean(1,keepdims=True))/(C.std(1,keepdims=True)+.02)
    fr=pitch[:,None]-opens; ok=(fr>=0)&(fr<=22); R=np.zeros((n,6,OPENB),np.float32)
    for s in range(6):
        x=np.arange(OPENB)[None]+np.clip(fr[:,s],0,22)[:,None]*.5; i=np.minimum(x.astype(int),BIN-2); w=np.clip(x-i,0,1); R[:,s]=(np.take_along_axis(C,i,1)*(1-w)+np.take_along_axis(C,i+1,1)*w)*ok[:,s,None]
    fit=np.zeros((n,6),np.float32)
    L=P.max(3); clean=(Ov[:,:,7]<.3)&(pitch[:,None]+12*np.log2(K)<124); Hz=440*2**((pitch[:,None]-69)/12)*K; B=np.clip(np.round(3*np.log2(Hz/70)),0,22).astype(int)
    ref=np.load("inputs_ref.npy") if Path("inputs_ref.npy").exists() else None; pb=np.clip((pitch-36)//3,0,17)
    if ref is None:
        ref=np.zeros((18,24)); 
        for b in range(18):
            m=(pb==b)&(group>=0); ref[b]=np.where(clean[m],L[m][:,7],0).sum(0)/np.maximum(clean[m].sum(0),1)
        np.save("inputs_ref.npy",ref)
    if Path("inputs_glob.npy").exists(): glob=np.load("inputs_glob.npy")
    else: j=group>=0; glob=np.stack([(z[:,:,None]*R[j]).sum(0)/z.sum(0)[:,None] for z in(post[j]*ok[j]*sure[j][:,None],(1-post[j])*ok[j]*sure[j][:,None])]); np.save("inputs_glob.npy",glob)
    eq=np.zeros((n,24),np.float32); D=np.zeros((n,8,24),np.float32); cnt=np.zeros(n)
    for g in np.unique(group[group>=0]):
        i=np.flatnonzero(group==g); Q,h=R[i],ok[i]; u=post[i]*h*sure[i][:,None]; v=(1-post[i])*h*sure[i][:,None]; own=lambda z,base:((z[:,:,None]*Q).sum(0)[None]-z[:,:,None]*Q+6*base)/((z.sum(0)[None]-z)[:,:,None]+6); fit[i]=((own(u,glob[0])-own(v,glob[1]))*Q).sum(2)/8*h
        res=(L[i][:,7]-ref[pb[i]]); m=clean[i]; a=np.bincount(B[i][m],res[m],23); c=np.bincount(B[i][m],minlength=23); e=(a+.5*np.r_[0,a[:-1]]+.5*np.r_[a[1:],0])/(c+.5*np.r_[0,c[:-1]]+.5*np.r_[c[1:],0]+5); eq[i]=e[B[i]]
        for p in np.unique(pitch[i]):
            j=i[pitch[i]==p]
            if len(j)>1: M=L[j]; D[j]=M-(M.sum(0)[None]-M)/(len(j)-1); cnt[j]=np.log1p(len(j)-1)
    X[:,:6*OPENB]=(R/3).reshape(n,-1); X[:,6*OPENB:6*OPENB+6]=fit; X[:,6*OPENB+6]=sure; a=GROUPS["eq"][0]; X[:,a:a+192]=(L-eq[:,None]).reshape(n,-1)-.5; X[:,a+192:a+216]=eq*3; a=GROUPS["same"][0]; X[:,a:a+192]=(D*3).reshape(n,-1); X[:,a+192]=cnt/3; return X
def sources():
    import st
    D,d=st.songs(); G,g=A.load(); gn=np.flatnonzero(g["n"]<=6); E,b,c=st.mixed(D,G,gn); u=np.unique(d["song"],return_inverse=True)[1]; v=np.unique(g["song"][gn],return_inverse=True)[1]; return E,d,len(u),b,c,np.r_[u,v+u.max()+1,np.full(c,-1)]
def make():
    import st
    t=time.time(); E,d,a,b,c,group=sources(); m=E["midi"].numpy(); fr=E["fret"].numpy(); op=m[:,None]-fr; [Path(f).unlink(missing_ok=True) for f in("inputs_ref.npy","inputs_glob.npy")]; fo=np.array([st.fold(x) for x in d["artist"]]); post=np.zeros((a+b,6),np.float32)
    for f in range(5): post[:a][fo==f]=np.exp(np.load(f"st6/all_{f}.npy"))
    pn=A.Net(False); pn.load_state_dict(torch.load("st6/pitch_0.pt")); post[a:]=np.exp(A.logp(pn.eval(),E,np.arange(a,a+b))); X=np.zeros((a+b+c,DIM),np.float16); X[:a+b]=parts(E["P"][:a+b],E["O"][:a+b],m[:a+b],op[:a+b],group[:a+b],post)
    for q in range(a+b,a+b+c if "quick" not in sys.argv else 0,40000): z=slice(q,min(q+40000,a+b+c)); X[z]=parts(E["P"][z],E["O"][z],m[z],op[z],group[z])
    np.save("inputs.npy",X); y=E["string"].numpy(); print(X.shape,np.isfinite(X).all(),round(time.time()-t),"s")
    ok=(fr>=0)&(fr<=22); f=np.where(ok,X[:,6*OPENB:6*OPENB+6].astype(np.float32),-99); g=np.log(post+1e-6); song=lambda r,s:100*np.mean([r[group[s]==k].mean() for k in np.unique(group[s]) if (group[s]==k).sum()>=15])
    for nm,s in(("songs",slice(0,a)),("GuitarSet",slice(a,a+b))): print(nm,"stretch against the song: right %.1f, first guess %.1f, both"%(song(f[s].argmax(1)==y[s],s),song(g[s].argmax(1)==y[s],s)),[(w,round(float(song((g[s]+w*f[s]).argmax(1)==y[s],s)),1)) for w in(.25,.5,1,2,4)])
class More(nn.Module):
    """many.Net with the extra inputs of the groups in use"""
    def __init__(s,kind):
        super().__init__(); s.net=A.Net(True); s.net.load_state_dict(torch.load("st6/pre.pt")); s.ix=torch.cat([torch.arange(a,a+n) for a,n in(GROUPS[k] for k in kind.split("+"))]); s.x=nn.Sequential(nn.Linear(len(s.ix),128),nn.ReLU(),nn.Dropout(.25),nn.Linear(128,64),nn.ReLU()); s.o=nn.Sequential(nn.Dropout(.25),nn.Linear(64+256+32+64,96),nn.ReLU(),nn.Linear(96,6)); old=s.net.o
        with torch.no_grad(): s.o[1].weight[:]=torch.cat([old[1].weight,torch.randn(96,64)*.03],1); s.o[1].bias[:]=old[1].bias; s.o[3].load_state_dict(old[3].state_dict())
    def forward(s,P,M,O,near,midi,fret,X):
        N=s.net; ok=(fret>=0)&(fret<=22); one=nn.functional.one_hot((midi-36).clamp(0,52),53).float(); x=torch.cat([N.p(torch.cat([one,fret.float().clamp(-12,24)/12,ok.float(),near],1)),N.a(N.conv(torch.cat([P,O[:,None]],1))),N.m(M),s.x(X[:,s.ix])],1); return s.o(x).masked_fill(~ok,-1e4)
def job(kind,j,J):
    import st
    torch.set_num_threads(int(os.environ.get("ST_THREADS","4"))); E,d,a,b,c,_=sources(); E["X"]=torch.from_numpy(np.load("inputs.npy")); A.KEYS=(*A.KEYS[:6],"X"); fo=np.array([st.fold(x) for x in d["artist"]])
    EVEN=kind.startswith("even_")
    from fourth import even
    for f in range(5)[j::J]:
        o=O/f"{kind}_{f}.npy"
        if o.exists(): continue
        t=time.time(); torch.manual_seed(f); tr=np.flatnonzero(fo!=f); w=np.zeros(a+b+c); w[tr]=st.fair(d,tr)*.55; w[a:a+b]=.15/b; w[a+b:]=.3/c
        if EVEN:
            for i in(tr,np.arange(a,a+b),np.arange(a+b,a+b+c)): w[i]=even(w[i],E["midi"].numpy()[i],E["string"].numpy()[i])
        net=A.fit(E,np.arange(a+b+c),True,int(os.environ.get("STEPS","5000")),w=w,smooth=.1,seed=f,net=More(kind.replace("even_","")),lr=1e-3); torch.save(net.state_dict(),o.with_suffix(".pt")); q=A.logp(net,E,np.flatnonzero(fo==f)); np.save(o,q); y=d["string"][fo==f]; z=np.load(f"st6/all_{f}.npy") if Path(f"st6/all_{f}.npy").exists() else q; print(kind,f,"clips right: %.2f, today's %.2f"%(100*(q.argmax(1)==y).mean(),100*(z.argmax(1)==y).mean()),round(time.time()-t),"s",flush=True)
def show():
    import st
    d=np.load("songs6.npz",allow_pickle=True); y,n,so,fr=(d[k] for k in("string","n","song","fret")); fo=np.array([st.fold(a) for a in d["artist"]]); L={"today's":"st6/all"}|{f.name[:-6]:str(f)[:-6] for f in sorted(O.glob("*_4.npy"))}; m=lambda r,q:100*np.mean([r[q&(so==s)].mean() for s in np.unique(so) if (q&(so==s)).sum()>=15])
    for k,p in L.items():
        if not all(Path(f"{p}_{f}.npy").exists() for f in range(5)): continue
        z=np.zeros((len(y),6))
        for f in range(5): z[fo==f]=np.load(f"{p}_{f}.npy")
        r=z.argmax(1)==y; print(f"{k:16s} all {m(r,n>0):.1f}  at once "+" ".join(f"{q}: {m(r,n==q):.1f}" for q in range(1,7))+"  frets "+" ".join(f"{a}-{b-1}: {m(r,(fr>=a)&(fr<b)):.1f}" for a,b in((0,5),(5,8),(8,10),(10,20))))
if __name__=="__main__": make() if sys.argv[1]=="make" else show() if sys.argv[1]=="show" else job(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
