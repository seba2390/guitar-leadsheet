"""The layer that reads a passage, in the shape of a hand: it follows where the hand lies on the neck through the notes, forwards
and backwards, and learns only some 40 numbers: how far each finger reaches, how readily the hand moves, how far to trust the
sound of a clear or an unclear note. (passage.py, free to learn anything, learned the songs by heart.)
handlayer.py SOUND PITCH NAME...   NAME: a key of KINDS"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,time,numpy as np,torch
from torch import nn
from multiprocessing import get_context
import passage as P
from passage import D,F,feats,fold,report
KINDS={"both":(1,1),"sound only":(0,1),"engine only":(1,0)}; SP=torch.nn.functional.softplus; PL=torch.arange(1,18)
class Hand(nn.Module):
    def __init__(s,use):
        super().__init__(); s.use=use; z=lambda *a:nn.Parameter(torch.tensor(a,dtype=torch.float)); s.c=z(.6); s.h=nn.Linear(7,1); s.p=nn.Linear(7,1); nn.init.zeros_(s.h.weight); nn.init.zeros_(s.p.weight); s.h.bias.data.fill_(.4); s.p.bias.data.fill_(0.)
        s.reach=z(4.,3.,2.,1.,0.,0.,0.,0.,1.,2.,3.,4.,5.); s.open=z(.3); s.move=z(-.6); s.stay=z(1.); s.time=z(1.5); s.where=z(0.,0.)
    def note(s,S,g):
        x=torch.cat([g,S[...,1].exp().amax(-1,keepdim=True)],-1); r=0
        if s.use[0]: r=r+SP(s.c)*S[...,0]
        if s.use[1]: r=r+SP(s.h(x))*S[...,1]+s.p(x)*S[...,2]
        return r
    def forward(s,S,g,t,ok):
        """S: notes x 6 x 6 of one passage"""
        fr=(S[...,3]*12).round().long(); off=(fr[None]-PL[:,None,None]).clamp(-4,8)+4; pen=torch.where(fr[None]==0,s.open,s.reach[off]); J=(s.note(S,g)[None]-pen).masked_fill(~ok[None],-60.); e=J.logsumexp(2)
        new=torch.cat([torch.ones(1,dtype=torch.bool),t[1:]-t[:-1]>.03]); u=new.long().cumsum(0)-1; n=int(u[-1])+1; when=t[new]; E=torch.zeros(n,len(PL)).index_add(0,u,e.T); far=(PL[:,None]-PL[None]).abs().float(); q=-(SP(s.move)*far.clamp(max=8)+SP(s.stay)*(far>0)); gap=when[1:]-when[:-1]; Q=(q[None]/(1+(gap-.25).clamp(min=0)*SP(s.time))[:,None,None]).log_softmax(2); x=PL/10.; pr=s.where[0]*x+s.where[1]*x*x
        A=[E[0]+pr]
        for i in range(1,n): a=E[i]+(A[-1][:,None]+Q[i-1]).logsumexp(0); A.append(a-a.detach().max())
        B=[torch.zeros(len(PL))]
        for i in range(n-2,-1,-1): b=(Q[i]+E[i+1][None]+B[-1][None]).logsumexp(1); B.append(b-b.detach().max())
        H=(torch.stack(A)+torch.stack(B[::-1]))[u].T-e; return (H[:,:,None]+J).logsumexp(0).masked_fill(~ok,-1e4)
def run(a):
    X,art,f,name,seed=a; torch.set_num_threads(1); torch.manual_seed(seed); r=np.random.default_rng(seed); LEN=64; tr=[k for k in X if fold(art[k])!=f and len(X[k][4])>=LEN]; te=[k for k in X if fold(art[k])==f]; net=Hand(KINDS[name]); T=int(os.environ.get("STEPS","120")); opt=torch.optim.Adam(net.parameters(),.03); sch=torch.optim.lr_scheduler.OneCycleLR(opt,.03,total_steps=T); by=[*{art[k] for k in tr}]; of={b:[k for k in tr if art[k]==b] for b in by}
    for _ in range(T):
        l=[]
        for _ in range(8):
            k=r.choice(of[by[r.integers(len(by))]]); i=int(r.integers(len(X[k][4])-LEN+1)); S,g,t,ok,y=(torch.from_numpy(np.ascontiguousarray(X[k][j][i:i+LEN])) for j in range(5)); y=y.long(); can=ok.gather(1,y[:,None])[:,0]
            if can.any(): l.append(nn.functional.cross_entropy(net(S,g,t,ok)[can],y[can]))
        loss=sum(l)/len(l); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
    out={}
    with torch.no_grad():
        for k in te: S,g,t,ok,y,inv=X[k]; out[k]=torch.log_softmax(net(*(torch.from_numpy(z) for z in(S,g,t,ok))),1).numpy()[inv]
    return name,f,seed,out,net.state_dict()
if __name__=="__main__":
    s,pl,*names=sys.argv[1:]; ks=[k for k in sorted(D) if (F/f"{k}.{s}.npy").exists()]; X={k:feats(k,s,pl) for k in ks}; art={k:D[k]["artist"] for k in ks}; t=time.time()
    with get_context("fork").Pool(int(os.environ.get("JOBS","5"))) as p:
        A={n:{} for n in names}; W={}
        for n,f,sd,o,w in p.imap_unordered(run,[(X,art,f,n,0) for n in names for f in range(5)]): W[n,f]=w; A[n].update(o)
        print(round(time.time()-t),"s of training",flush=True); torch.save(W,"handlayer.pt")
        for n in names: np.save(F/f"mixed_hand_{s}_{n.replace(' ','_')}.npy",A[n],allow_pickle=True); report(A[n],ks,p,n)
        w=W[names[0],0]; print({k:np.round(v.numpy(),2).tolist() for k,v in w.items()})
