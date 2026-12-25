"""The layer that reads a passage (passage.py), with enough to learn from: SynthTab's 20,000 tabs first, then the train songs.
Those tabs have no recordings. What the string network would say of their notes is borrowed: each passage gets one train song
as its ear, and each note what the network (that never heard that artist) said of one of that song's notes with the same pitch on the same
string, right or wrong. So it practises on the network's own mistakes. The song's fold is held out of the ears too.
lots.py pack | lots.py train SOUND PITCH   (STEPS on SynthTab, FINE on the songs)"""
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ.setdefault("WIDE","128"); os.environ.setdefault("DROP","0.1")
import sys,time,pickle,numpy as np,torch
from torch import nn
from multiprocessing import get_context
STICK=float(os.environ.get("STICK","0")); TAG=os.environ.get("TAG",""); STD=np.array([40,45,50,55,59,64])
def pack():
    """every guitar in standard tuning, its strokes one after another"""
    out=[]; n=0
    for name,G,_ in pickle.load(open("synthtab/synthtab.pkl","rb")):
        seen=set()
        for notes,by,strings in G:
            if list(np.asarray(strings))!=list(STD): continue
            a=notes[np.lexsort((notes[:,2],notes[:,0]))]; a=a[(a[:,1]>=0)&(a[:,1]<6)]; f=a[:,2]-STD[a[:,1].astype(int)]; a=a[(f>=0)&(f<=19)]; key=(len(a),a[:20].tobytes())
            if len(a)<130 or key in seen: continue
            seen.add(key); out.append(a); n+=1
    at=np.r_[0,np.cumsum([len(a) for a in out])]; a=np.concatenate(out); np.savez("synthtab/pack.npz",t=a[:,0].astype(np.float32),pitch=a[:,2].astype(np.uint8),string=a[:,1].astype(np.uint8),at=at); f=a[:,2]-STD[a[:,1].astype(int)]; print(n,"guitars",len(a),"notes; at fret 10+ %.3f"%(f>=10).mean())
if __name__=="__main__" and sys.argv[1]=="pack": pack(); sys.exit()
import passage as P
from passage import D,F,feats,fold,report,Layer,LEN,lsm
class Ears:
    """what the network said, by song, pitch and string"""
    def __init__(s,X,art,f):
        rows=[]; s.S=[]; s.G=[]; n=0
        for i,k in enumerate(sorted(X)):
            if fold(art[k])==f or list(np.array(D[k]["strings"]))!=list(STD): continue
            S,g,t,ok,y,inv=X[k]; o=np.argsort(inv); p=np.asarray(D[k]["pitch"])[np.argsort(inv)] if False else (S[:,0,3]*12+STD[0]).round().astype(int)
            fr=(S[...,3]*12).round(); full=np.abs(fr[:,0]+STD[0]-(fr[:,5]+STD[5]))<.5  # clipped frets tell the pitch wrongly at one end only
            p=np.where(full,p,np.where(fr[:,0]<24,fr[:,0]+STD[0],fr[:,5]+STD[5])).astype(int); q=ok[np.arange(len(y)),y]; w=np.flatnonzero(q); rows.append(np.c_[np.full(len(w),len(rows)),p[w],y[w],w+n]); s.S.append(S[:,:,1:3]); s.G.append(g[:,1:4]); n+=len(y)
        r=np.concatenate(rows); s.S=np.concatenate(s.S); s.G=np.concatenate(s.G); s.n=len(rows); s.of=s.table(r[:,0]*1024+r[:,1]*8+r[:,2],r[:,3]); s.any=s.table(r[:,1]*8+r[:,2],r[:,3]); s.far=s.table(r[:,2],r[:,3])
    def table(s,key,row): o=np.argsort(key,kind="stable"); return key[o],row[o]
    def pick(s,T,key,r): a=np.searchsorted(T[0],key,"left"); b=np.searchsorted(T[0],key,"right"); i=a+(r.random(len(key))*(b-a)).astype(int); return np.where(b>a,T[1][np.minimum(i,len(T[1])-1)],-1)
    def __call__(s,p,y,r):
        k=int(r.integers(s.n)); i=s.pick(s.of,k*1024+p*8+y,r); m=i<0
        if m.any(): i[m]=s.pick(s.any,p[m]*8+y[m],r)
        if STICK:  # a network that is wrong about a note is wrong about it all through a passage
            u,first=np.unique(p*8+y,return_index=True); same=i[first][np.searchsorted(u,p*8+y)]; i=np.where(r.random(len(i))<STICK,same,i)
        return i
class Tabs:
    def __init__(s): z=np.load("synthtab/pack.npz"); s.t,s.p,s.y,s.at=(z[k] for k in("t","pitch","string","at")); w=np.sqrt(np.diff(s.at)); s.c=np.cumsum(w)/w.sum()
    def __call__(s,ears,r):
        while True:
            k=min(int(np.searchsorted(s.c,r.random())),len(s.at)-2); i=int(r.integers(s.at[k],s.at[k+1]-LEN+1)); p,y,t=s.p[i:i+LEN].astype(int),s.y[i:i+LEN].astype(int),s.t[i:i+LEN]; j=ears(p,y,r)
            if (j>=0).mean()>.9: break
        fr=p[:,None]-STD; ok=(fr>=0)&(fr<=19); S=np.zeros((LEN,6,6),np.float32); S[...,1:3]=np.where((j>=0)[:,None,None],ears.S[j],0); u=j<0; S[u,:,1:3]=np.where(ok[u],-np.log(ok[u].sum(1,keepdims=True)),-9.)[...,None]; S[...,1:3]=np.where(ok[...,None],S[...,1:3],-9.); S[...,3]=np.clip(fr,-6,24)/12; S[...,4]=ok; S[...,5]=fr==0
        if STICK: S[...,1:3]=np.maximum(S[...,1:3]*np.exp(r.normal(0,.25)),-9.)
        gap=np.diff(t,prepend=t[0]); st=np.cumsum(gap>.03); n=np.bincount(st)[st]; g=np.c_[np.minimum(n,6)/6,np.where(u[:,None],0,ears.G[j]),np.log1p(np.clip(gap,0,3)*10),(gap<=.03)*1.]; return S,g.astype(np.float32),t-t[0],ok,y
def step(net,opt,sch,Q): S,g,t,ok,y=(torch.from_numpy(np.stack([p[j] for p in Q])) for j in range(5)); y=y.long(); o=net(S,g,t,ok); can=ok.gather(2,y[...,None])[...,0]; loss=nn.functional.cross_entropy(o[can],y[can]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step(); return loss.item(),(o[can].argmax(1)==y[can]).float().mean().item()
def hear(net,X,ks):
    net.eval(); out={}
    with torch.no_grad():
        for k in ks: S,g,t,ok,y,inv=X[k]; o=[torch.log_softmax(net(*(torch.from_numpy(z[a:a+1200])[None] for z in(S,g,t,ok)))[0],1).numpy() for a in range(0,len(y),1200)]; out[k]=np.concatenate(o)[inv]
    net.train(); return out
def run(a):
    X,art,f,W=a; torch.set_num_threads(int(os.environ.get("THREADS","1"))); torch.manual_seed(f); r=np.random.default_rng(f); ears=Ears(X,art,f); tabs=W; te=[k for k in X if fold(art[k])==f]; tr=[k for k in X if fold(art[k])!=f and len(X[k][4])>=LEN]; net=Layer((0,1)); T=int(os.environ.get("STEPS","3000")); opt=torch.optim.AdamW(net.parameters(),1.5e-3,weight_decay=.03); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1.5e-3,total_steps=T); L=[]; t0=time.time(); O={}
    for q in range(T):
        L.append(step(net,opt,sch,[tabs(ears,r) for _ in range(24)]))
        if (q+1)%500==0: v=hear(net,X,te); print(f"fold {f} step {q+1}: tabs loss {np.mean([l[0] for l in L[-300:]]):.3f} right {100*np.mean([l[1] for l in L[-300:]]):.1f} | songs note by note {100*np.mean([(v[k].argmax(1)==D[k]['string']).mean() for k in te]):.2f}, {time.time()-t0:.0f} s",flush=True)
    O["tabs only"]=hear(net,X,te); torch.save(net.state_dict(),f"lots{TAG}_{f}.pt"); T=int(os.environ.get("FINE","150")); opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-4,total_steps=T); by=[*{art[k] for k in tr}]; of={b:[k for k in tr if art[k]==b] for b in by}
    for q in range(T):
        Q=[]
        for i in range(24):
            if i%2: Q.append(tabs(ears,r)); continue
            k=r.choice(of[by[r.integers(len(by))]]); i=int(r.integers(len(X[k][4])-LEN+1)); z=[X[k][j][i:i+LEN] for j in range(5)]; z[0]=z[0].copy(); z[0][...,0]=0; z[2]=z[2]-z[2][0]; Q.append(z)
        step(net,opt,sch,Q)
    O["then songs"]=hear(net,X,te); return O
if __name__=="__main__":
    s,pl=sys.argv[2:4]; ks=[k for k in sorted(D) if (F/f"{k}.{s}.npy").exists()]; X={k:feats(k,s,pl) for k in ks}; art={k:D[k]["artist"] for k in ks}; W=Tabs(); A={}
    with get_context("fork").Pool(int(os.environ.get("JOBS","5"))) as p:
        for O in p.imap_unordered(run,[(X,art,f,W) for f in range(5)]):
            for n,v in O.items(): A.setdefault(n,{}).update(v)
        for n,O in A.items(): np.save(F/f"mixed_lots{TAG}_{s}_{n.replace(' ','_')}.npy",O,allow_pickle=True); report(O,ks,p,n)
        report({k:np.load(F/f"{k}.{s}.npy") for k in ks},ks,p,"today's network, each note by itself")
