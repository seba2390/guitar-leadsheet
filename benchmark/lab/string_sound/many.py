"""GuitarSet: every note with the others that sound with it. The network is told their pitches, and where their overtones
fall on this note's. many.py cut | many.py JOB (0..3)"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import json,sys,itertools,time,numpy as np,torch
from pathlib import Path
from multiprocessing import Pool
from torch import nn
from clips import clip,CENTS,HARM,SR
import net as N
R=Path.home()/"leadsheet-bench/repo/bench/data/guitarset/tracks"; OPEN=np.array([40,45,50,55,59,64]); KINDS=("sound","pitch")
def over(m,others):
    """1 where an overtone of another note lies on this note's picture"""
    if not len(others): return np.zeros((HARM,len(CENTS)),np.float16)
    mine=1200*np.log2(np.arange(1,HARM+1))[:,None]+CENTS+100*m; his=(1200*np.log2(np.arange(1,41))+100*np.array(others)[:,None]).ravel(); return np.exp(-(np.abs(mine[...,None]-his).min(-1)/25)**2).astype(np.float16)
def near(m,others):
    x=np.zeros(61,np.float16)
    for o in others: x[int(np.clip(o-m,-30,30))+30]+=1
    return x
def one(d):
    import soundfile as sf
    y,sr=sf.read(d/"audio.wav",dtype="float32",always_2d=True); y=y.mean(1); L=[n for n in json.loads((d/"truth.json").read_text())["notes"] if n["end"]-n["start"]>.06]; a=np.array([n["start"] for n in L]); z=np.array([n["end"] for n in L]); p=np.array([n["pitch"] for n in L]); out=[]
    for i,n in enumerate(L):
        if not 0<=n["fret"]<=19: continue
        t=a[i]; o=np.minimum(z,min(z[i],t+.15))-np.maximum(a,t-.02); o[i]=0; w=np.flatnonzero(o>.04); w=w[p[w]!=p[i]]
        g=np.flatnonzero(np.abs(a-t)<=.03); P,M,k=clip(y,t,p[i]); out.append((P,M,over(p[i],p[w]),near(p[i],p[w]),p[i],n["string"],len(w)+1,int(g.min()),len(g),k["share"],t))
    return d.name,out
def cut():
    with Pool(6) as q: X=[(n,*o) for n,L in q.map(one,sorted(R.iterdir()),chunksize=2) for o in L]
    np.savez("many.npz",song=np.array([x[0] for x in X]),**{k:np.stack([x[i] for x in X]) for i,k in enumerate(("P","M","O","near"),1)},**{k:np.array([x[i] for x in X]) for i,k in enumerate(("pitch","string","n","stroke","size","share","t"),5)}); print(len(X),"notes; sounding at once",np.bincount([x[7] for x in X]))
class Net(nn.Module):
    def __init__(s,sound=True,ch=int(os.environ.get("NET_CH",32)),hid=int(os.environ.get("NET_HID",160)),drop=.25):
        super().__init__(); s.sound=sound
        if sound:
            bn=nn.BatchNorm2d; s.conv=nn.Sequential(nn.Conv2d(9,ch,3,stride=(1,2),padding=1),bn(ch),nn.ReLU(),nn.Conv2d(ch,ch,3,stride=(2,1),padding=1),bn(ch),nn.ReLU(),nn.Conv2d(ch,2*ch,3,stride=(1,2),padding=1),bn(2*ch),nn.ReLU(),nn.Conv2d(2*ch,16,1),nn.ReLU())
            s.a=nn.Sequential(nn.Flatten(),nn.Dropout(drop),nn.Linear(16*12*6,hid),nn.ReLU()); s.m=nn.Sequential(nn.Flatten(),nn.Linear(3*48,32),nn.ReLU())
        s.p=nn.Sequential(nn.Linear(53+12+61,64),nn.ReLU()); s.o=nn.Sequential(nn.Dropout(drop),nn.Linear(64+(hid+32 if sound else 0),96),nn.ReLU(),nn.Linear(96,6))
    def forward(s,P,M,O,near,midi,fret):
        ok=(fret>=0)&(fret<=22); one=nn.functional.one_hot((midi-36).clamp(0,52),53).float(); x=s.p(torch.cat([one,fret.float().clamp(-12,24)/12,ok.float(),near],1))
        if s.sound: x=torch.cat([x,s.a(s.conv(torch.cat([P,O[:,None]],1))),s.m(M)],1)
        return s.o(x).masked_fill(~ok,-1e4)
KEYS=("P","M","O","near","midi","fret")
def batch(D,i): return [D[k][i].float() if D[k].dtype==torch.float16 else D[k][i] for k in KEYS]
def fit(D,tr,sound=True,steps=1500,size=128,lr=2e-3,seed=0,w=None,net=None,smooth=.03,shake=True):
    torch.manual_seed(seed); net=net or Net(sound); w=torch.ones(len(tr)) if w is None else torch.as_tensor(w,dtype=torch.float); tr=torch.as_tensor(tr); opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps); net.train()
    for q in range(steps):
        i=tr[torch.multinomial(w,size,replacement=True)]; x=batch(D,i)
        if sound and shake: x[0],x[1]=N.shake(x[0],x[1],None)
        ls=torch.log_softmax(net(*x),1); ok=(x[5]>=0)&(x[5]<=22); loss=-((1-smooth)*ls.gather(1,D["string"][i][:,None])[:,0]+smooth*(ls.masked_fill(~ok,0).sum(1)/ok.sum(1))).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()
@torch.no_grad()
def logp(net,D,ix): return torch.cat([torch.log_softmax(net(*batch(D,i)),1).clamp(min=-12) for i in torch.as_tensor(ix).split(2048)]).numpy()
def load():
    d=np.load("many.npz"); m=d["pitch"]; D={k:torch.from_numpy(d[k]) for k in("P","M","O","near")}; D.update(midi=torch.from_numpy(m).long(),fret=torch.from_numpy(m[:,None]-OPEN).long(),string=torch.from_numpy(d["string"]).long()); return D,{k:d[k] for k in("song","n","stroke","size","share","pitch","string","t")}
def joint(lp,d,ix):
    """notes struck together: each its own string, within one hand"""
    out=np.full(len(d["n"]),-1); L={}
    for i in ix: L.setdefault((d["song"][i],d["stroke"][i]),[]).append(i)
    for v in L.values():
        v=v[:6]; best=None
        for on in itertools.permutations(range(6),len(v)):
            f=d["pitch"][v]-OPEN[list(on)]
            if f.min()<0: continue
            g=f[f>0]; c=lp[v,list(on)].sum()-(3*max(np.ptp(g)-4,0) if len(g) else 0)
            if best is None or c>best[0]: best=(c,on)
        for i,s in zip(v,best[1] if best else lp[v].argmax(1)): out[i]=s
    return out
def job(j):
    torch.set_num_threads(1); D,d=load(); who=np.array([s[:2] for s in d["song"]]); n=d["n"]; T=[(p,k) for k in("pitch","shared 1-3","one only","two only","three only","shared all") for p in sorted(set(who))]
    for p,k in T[j::4]:
        f=Path(f"many_{p}_{k.replace(' ','_')}.npy")
        if f.exists(): continue
        t=time.time(); sel={"pitch":n<=6,"shared 1-3":n<=3,"one only":n==1,"two only":n==2,"three only":n==3,"shared all":n<=6}[k]; tr=np.flatnonzero((who!=p)&sel); te=np.flatnonzero(who==p); cnt=np.bincount(n[tr],minlength=20); w=1/np.sqrt(cnt[n[tr]])
        net=fit(D,tr,k!="pitch",{"pitch":1000,"shared 1-3":2500,"shared all":3000}.get(k,1500),w=w); out=np.full((len(n),6),np.nan,np.float32); out[te]=logp(net,D,te); np.save(f,out[te]); print(p,k,len(tr),round(time.time()-t),"s",flush=True)
def show():
    D,d=load(); who=np.array([s[:2] for s in d["song"]]); n=d["n"]
    for k in("pitch","shared 1-3","one only","two only","three only","shared all"):
        lp=np.full((len(n),6),-12.); got=np.zeros(len(n),bool)
        for p in sorted(set(who)):
            f=Path(f"many_{p}_{k.replace(' ','_')}.npy")
            if f.exists(): lp[who==p]=np.load(f); got|=who==p
        if not got.any(): continue
        a=lp.argmax(1); q=joint(lp,d,np.flatnonzero(got)); print(f"{k:12s}"+"  ".join(f"{x} at once: {100*(a==d['string'])[got&(n==x)].mean():.1f}/{100*(q==d['string'])[got&(n==x)].mean():.1f}" for x in range(1,7)),"players",len(set(who[got])))
if __name__=="__main__": cut() if sys.argv[1]=="cut" else show() if sys.argv[1]=="show" else job(int(sys.argv[1]))
