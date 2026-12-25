"""Every guitar is strung differently: learn how each string sounds in THIS song from the notes placed so far, then judge each
pitch by what was learned from the other pitches. No labels are used. adapt.py SOUND PITCH"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,pickle,numpy as np,torch
from pathlib import Path
from multiprocessing import Pool
import many as A,st
from stretch import measure
F=Path("full"); D=pickle.load(open("d.pkl","rb"))
def run(a):
    k,name=a; torch.set_num_threads(1); d=D[k]; q=np.load(F/f"{k}.npz"); h=np.load(F/f"{k}.{name}.npy"); w=Path(name+".pt") if name.startswith("zero") else st.OUT/f"{name}_{st.fold(d['artist'])}.pt"; net=A.Net(True); net.load_state_dict(torch.load(w)); net.eval(); m=q["pitch"]; fr=m[:,None]-q["strings"]; ok=(fr>=0)&(fr<=19); keep=[]; net.o[2].register_forward_hook(lambda _m,_i,o:keep.append(o.numpy().copy()))
    E={x:torch.from_numpy(q[x]) for x in("P","M","O","near")}; E.update(midi=torch.from_numpy(m).long(),fret=torch.from_numpy(fr).long()); A.logp(net,E,np.arange(len(m))); z=np.concatenate(keep); z=(z-z.mean(0))/(z.std(0)+.1); b=np.array([measure(p) for p in q["P"]]); z=np.c_[z,np.clip(b[:,:1]+4.5,-2,2)*2,np.eye(1)[np.zeros(len(m),int)]]
    cost=np.where(ok,d["cost"],60.); s=d["string"]; base=(cost.argmin(1)==s).mean(); H=np.where(ok,h,-60); mix=cost-.5*H; one=(mix.argmin(1)==s).mean(); clear=((q["rel"]>.8)&(q["rise"]>2)).astype(float)*.9+.1; out={}
    pr=np.exp(-(mix-mix.min(1,keepdims=True))); pr/=pr.sum(1,keepdims=True); hold=(m*7919)%5; Z=torch.from_numpy(z).float(); O=torch.from_numpy(ok)
    # the stretch each string would show: from the frets, a straight line per string; the rest: a small linear layer
    for l2 in(3e-3,3e-2):
        add=np.zeros((len(m),6))
        for g in range(5):
            tr=np.flatnonzero(hold!=g); te=np.flatnonzero(hold==g)
            if len(tr)<40 or not len(te): continue
            W=torch.zeros(z.shape[1],6,requires_grad=True); fx=torch.zeros(6,requires_grad=True); P=torch.from_numpy(pr[tr]).float(); prior=torch.from_numpy(np.where(ok,-np.log(ok.sum(1,keepdims=True)),-60)).float(); c=torch.from_numpy(clear[tr]*(1-(-(pr*np.log(pr+1e-9)).sum(1)[tr])/1.8).clip(0,1)).float(); opt=torch.optim.LBFGS([W],max_iter=40,line_search_fn="strong_wolfe")
            def loss():
                opt.zero_grad(); L=torch.log_softmax((Z[tr]@W).masked_fill(~O[tr],-60),1); l=-(P*L.clamp(min=-20)).sum(1)@c/c.sum()+l2*(W**2).sum(); l.backward(); return l
            opt.step(loss); L=torch.log_softmax((Z[te]@W).masked_fill(~O[te],-60),1); add[te]=L.detach().numpy()
        for w2 in(.5,1.,2.): out[l2,w2]=((mix-w2*np.where(ok,add,0)+np.where(ok,0,60)).argmin(1)==s).mean()
    return k,base,one,out
if __name__=="__main__":
    ks=[(k,sys.argv[1]) for k in sorted(D) if (F/f"{k}.{sys.argv[1]}.npy").exists()]
    with Pool(5) as p: R=p.map(run,ks,chunksize=1)
    b=np.array([r[1] for r in R])*100; o=np.array([r[2] for r in R])*100; print(len(R),"songs: fingering %.2f, with the sound %.2f"%(b.mean(),o.mean()))
    for q in R[0][3]: v=np.array([r[3][q] for r in R])*100; low=b<70; print(q,"with this song's own strings: %.2f; up %d down %d against the sound alone; songs under 70%%: %.1f -> %.1f -> %.1f"%(v.mean(),(v>o+.5).sum(),(v<o-.5).sum(),b[low].mean(),o[low].mean(),v[low].mean()))
