"""The layer that reads a passage: for each note it sees what the string network and the engine made of the 16 notes before
and the 16 after it, and where they lie on the neck, so that the clear ones place the unclear ones. The layers under it never
heard the artist, and neither did it. passage.py SOUND PITCH NAME... (NAME: a key of KINDS)"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,time,numpy as np,torch
from pathlib import Path
from torch import nn
from multiprocessing import get_context
from final import D,one
from st import fold
F=Path("full"); NEAR=int(os.environ.get("NEAR","16")); LEN=112; D_=int(os.environ.get("WIDE","72")); H=4; SHIFT=int(os.environ.get("SHIFT","0")); HOLD=float(os.environ.get("HOLD","0")); DROP=float(os.environ.get("DROP","0.15")); TAG=os.environ.get("TAG","")
KINDS={"sound only":(0,1),"engine only":(1,0),"both":(1,1)}
lsm=lambda x:(lambda y:y-np.log(np.exp(y).sum(1,keepdims=True)))(x-x.max(1,keepdims=True))
def feats(k,sound,plain):
    d=D[k]; q=np.load(F/f"{k}.npz"); h,p=np.load(F/f"{k}.{sound}.npy"),np.load(F/f"{k}.{plain}.npy"); fr=d["pitch"][:,None]-np.array(d["strings"]); ok=(fr>=0)&(fr<=19); t=np.asarray(d["start"],float); L=lambda x:np.maximum(lsm(np.where(ok,x,-60.)),-9.)
    o=np.lexsort((d["pitch"],np.cumsum(np.diff(t,prepend=t[0])>.03))); gap=np.diff(t[o],prepend=t[o][0]); inv=np.argsort(o)
    S=np.stack([L(-d["cost"]),L(h),L(p),np.clip(fr,-6,24)/12.,ok*1.,(fr==0)*1.],2)[o]; g=np.c_[np.minimum(q["n"],6)/6,np.clip(q["rise"],-5,20)/10,np.clip(q["rel"],0,2),q["share"]][o]; g=np.c_[g,np.log1p(np.clip(gap,0,3)*10),(gap<=.03)*1.]
    return S.astype(np.float32),g.astype(np.float32),t[o].astype(np.float32),ok[o],np.asarray(d["string"])[o],inv
def slide(p,r):
    """the same passage some frets higher or lower on the neck: nothing but the fret numbers changes. Only where no open string is played"""
    S,g,t,ok,y=p
    if not SHIFT: return p
    f=np.round(S[...,3]*12); mine=f[np.arange(len(y)),y]
    if (mine<=0).mean()>.02: return p
    a,b=max(-SHIFT,1-int(mine[mine>0].min())),min(SHIFT,19-int(mine.max()))
    if b<=a: return p
    k=int(r.integers(a,b+1)); f=f+k; can=(f>=0)&(f<=19)&ok; S=S.copy(); S[...,3]=np.clip(f,-6,24)/12; S[...,4]=can; S[...,5]=f==0; return [S,g,t,can,y]
class Layer(nn.Module):
    def __init__(s,use):
        super().__init__(); s.use=use; s.inp=nn.Sequential(nn.Linear(6*6+6,D_),nn.LayerNorm(D_)); s.n1,s.n2=(nn.ModuleList(nn.LayerNorm(D_) for _ in range(2)) for _ in range(2)); s.q=nn.ModuleList(nn.Linear(D_,3*D_) for _ in range(2)); s.o=nn.ModuleList(nn.Linear(D_,D_) for _ in range(2)); s.f=nn.ModuleList(nn.Sequential(nn.Linear(D_,2*D_),nn.GELU(),nn.Dropout(DROP),nn.Linear(2*D_,D_)) for _ in range(2)); s.far=nn.Parameter(torch.zeros(2,H,2*NEAR+1)); s.slow=nn.Parameter(torch.full((2,H),.3)); s.drop=nn.Dropout(DROP); s.out=nn.Linear(D_,6); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias); s.w=nn.Parameter(torch.tensor([.6*use[0],.6*use[1]]))
    def forward(s,S,g,t,ok):
        S=S.clone()
        if s.training: hide=(torch.rand(S.shape[:2])<.12)[...,None]; S[...,1]=torch.where(hide,S[...,2],S[...,1]+torch.randn_like(S[...,1])*.4); S[...,0]=S[...,0]+torch.randn_like(S[...,0])*.4
        if not s.use[0]: S[...,0]=0
        if not s.use[1]: S[...,1]=0; S[...,2]=0
        B,N=S.shape[:2]; x=s.inp(torch.cat([(S/torch.tensor([4.,4.,4.,1,1,1])).flatten(2),g],2)); i=torch.arange(N); r=i[None]-i[:,None]; away=r.abs()>NEAR; dt=(t[:,None]-t[:,:,None]).abs().clamp(max=8)
        for l in range(2):
            q,k,v=s.q[l](s.n1[l](x)).view(B,N,3,H,-1).permute(2,0,3,1,4); a=q@k.transpose(-1,-2)/q.shape[-1]**.5+s.far[l][:,r.clamp(-NEAR,NEAR)+NEAR]-s.slow[l].abs()[None,:,None,None]*dt[:,None]; a=a.masked_fill(away,-1e4).softmax(-1); x=x+s.drop(s.o[l]((a@v).transpose(1,2).reshape(B,N,-1))); x=x+s.drop(s.f[l](s.n2[l](x)))
        s.said=s.out(x); return (s.said+s.w[0]*S[...,0]+s.w[1]*S[...,1]).masked_fill(~ok,-1e4)
def run(a):
    X,art,f,name,seed=a; torch.set_num_threads(int(os.environ.get("THREADS","2"))); torch.manual_seed(seed); r=np.random.default_rng(seed); tr=[k for k in X if fold(art[k])!=f and len(X[k][4])>=LEN]; te=[k for k in X if fold(art[k])==f]; net=Layer(KINDS[name]); T=int(os.environ.get("STEPS","1200")); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=T); by=[*{art[k] for k in tr}]; of={b:[k for k in tr if art[k]==b] for b in by}
    for _ in range(T):
        P=[]
        for _ in range(24): k=r.choice(of[by[r.integers(len(by))]]); i=int(r.integers(len(X[k][4])-LEN+1)); P.append(slide([X[k][j][i:i+LEN] for j in range(5)],r))
        S,g,t,ok,y=(torch.from_numpy(np.stack([p[j] for p in P])) for j in range(5)); o=net(S,g,t,ok); can=ok.gather(2,y.long()[...,None])[...,0]; loss=nn.functional.cross_entropy(o[can],y[can].long(),label_smoothing=0.)+HOLD*(net.said**2).mean()
        if o[can].numel(): opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
        sch.step()
    net.eval(); out={}
    with torch.no_grad():
        for k in te: S,g,t,ok,y,inv=X[k]; o=[torch.log_softmax(net(*(torch.from_numpy(z[a:a+1200])[None] for z in(S,g,t,ok)))[0],1).numpy() for a in range(0,len(y),1200)]; out[k]=np.concatenate(o)[inv]
    return name,f,seed,out,[net.state_dict()]
def report(O,ks,p,name):
    base=100*np.array(p.map(one,[(k,np.minimum(D[k]["cost"],60.)) for k in ks]))[:,1]; low=base<70; hi=lambda k:(d:=D[k])["pitch"]-np.array(d["strings"])[d["string"]]
    A=lambda sel:100*np.mean([(O[k].argmax(1)==D[k]["string"])[sel(k)].mean() for k in ks if sel(k).sum()>=15]); print(f"{name}: note by note {A(lambda k:hi(k)>=0):.2f}  open-7 {A(lambda k:hi(k)<8):.1f}  frets 8-9 {A(lambda k:(hi(k)>7)&(hi(k)<10)):.1f}  10+ {A(lambda k:hi(k)>9):.1f}")
    for m in(.5,.7,1.):
        r=100*np.array(p.map(one,[(k,(1-m)*np.minimum(D[k]["cost"],60.)+m*np.minimum(-O[k],60.)) for k in ks]))[:,2]; e=r-base; print(f"    through the engine, share {m}: {r.mean():.2f}  up {(e>.5).sum()} down {(e<-.5).sum()} (more than 3: {(e<-3).sum()})  songs under 70%: {base[low].mean():.1f} -> {r[low].mean():.1f}",flush=True)
if __name__=="__main__":
    s,pl,*names=sys.argv[1:]; ks=[k for k in sorted(D) if (F/f"{k}.{s}.npy").exists()]; X={k:feats(k,s,pl) for k in ks}; art={k:D[k]["artist"] for k in ks}; t=time.time(); J=[(X,art,f,n,sd) for n in names for sd in range(int(os.environ.get("SEEDS","2"))) for f in range(5)]
    with get_context("fork").Pool(int(os.environ.get("JOBS","4"))) as p:
        A={n:{} for n in names}; W={}
        for n,f,sd,o,w in p.imap_unordered(run,J):
            W[n,f,sd]=w[0]
            for k,v in o.items(): A[n][k]=A[n].get(k,0)+np.exp(v)
        print(round(time.time()-t),"s of training",flush=True); torch.save(W,f"passage{TAG}.pt")
        for n in names: O={k:np.log(v/v.sum(1,keepdims=True)+1e-9) for k,v in A[n].items()}; np.save(F/f"mixed_passage{TAG}_{s}_{n.replace(' ','_')}.npy",O,allow_pickle=True); report(O,ks,p,n)
        if len(names)==1: sys.exit()
        E={k:np.load(F/f"{k}.{s}.npy") for k in ks}; report(E,ks,p,"today's network, each note by itself")
