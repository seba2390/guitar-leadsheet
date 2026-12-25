"""Without a network: how much each note's overtones are stretched, and whether that agrees with the string in the tab.
B from the overtones' places in the long window; string s at fret f should have B(s) * 2^(f/6)."""
import sys,numpy as np
from clips import CENTS,HARM
def measure(P):
    """(log10 B, how sure): the stretch that lines the overtones up best, tried from 1e-6 to 3e-3"""
    X=np.asarray(P[7],float); k=np.arange(1,HARM+1); X=np.clip(X-.35,0,None); X=X/(X.max(1,keepdims=True)+.05); Bs=np.geomspace(1e-6,3e-3,60); best=[]
    for off in(-12,-6,0,6,12):
        c=865.6*Bs[:,None]*k**2+off; j=(c-CENTS[0])/6; i=np.clip(j.astype(int),0,len(CENTS)-2); w=np.clip(j-i,0,1); ok=(c>=CENTS[0])&(c<=CENTS[-1]); best.append((np.where(ok,X[k-1,i]*(1-w)+X[k-1,i+1]*w,X.mean(1))*np.minimum(k,8)).sum(1))
    v=np.max(best,0); j=int(v.argmax()); return np.log10(Bs[j]),float((v[j]-np.median(v))/(np.median(v)+1e-9))
def look(d,nm,fret,string,sel,group):
    ix=np.flatnonzero(sel); M=np.array([measure(d["P"][i]) for i in ix]); b,q=M.T; f,s=fret[ix],string[ix]; ref=b-f/6*np.log10(2); good=q>np.percentile(q,30)
    print(f"{nm}: {len(ix)} notes; stretch x1e6 for the open string, by string EADGBe:",[int(10**np.median(ref[good&(s==x)])*1e6) if (good&(s==x)).sum()>8 else None for x in range(6)])
    # the same pitch on two strings in the same song: does the thicker one stretch more?
    win=tot=0; g=group[ix]; p=d["pitch"][ix]
    for key in set(zip(g,p)):
        w=good&(g==key[0])&(p==key[1])
        for x in range(5):
            u,v=b[w&(s==x)],b[w&(s==x+1)]
            if len(u)>=2 and len(v)>=2: n=min(len(u),len(v)); win+=n*((u[:,None]>v).mean()+.5*(u[:,None]==v).mean()); tot+=n
    print(f"   same pitch on neighbouring strings of one song: the lower string stretches more {100*win/max(tot,1):.0f}% of the time ({tot} notes; 50 = nothing to hear)")
if __name__=="__main__":
    import st
    g=np.load("many.npz"); G={k:g[k] for k in("P","pitch","string","n","song","share")}; O=np.array([40,45,50,55,59,64]); look(G,"GuitarSet",G["pitch"]-O[G["string"]],G["string"],(G["n"]==1)&(G["share"]>.6)&(np.arange(len(G["n"]))%3==0),np.array([s[:2] for s in G["song"]]))
    d=np.load(sys.argv[1]); d={k:d[k] for k in d.files}; K=st.kind(d["program"]); ph=d["pitch"]-d["tuning"][np.arange(len(d["string"])),d["string"]]
    for k in("steel","clean","overdriven","distorted"): look(d,"songs, "+k,ph,d["string"],(d["n"]==1)&(K==k)&(d["share"]>.6),d["song"])
    for s in np.unique(d["song"]):
        q=(d["n"]<=2)&(d["song"]==s)
        if q.sum()>150: look(d,s,ph,d["string"],q,d["song"])
