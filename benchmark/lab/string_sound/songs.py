"""The notes of the train songs, alone or up to three at once, cut out of the separated guitar. Only clear ones are kept: the
song lines up with its tab, the note's own overtones rise where it starts, and it is loud next to every other pitch."""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,pickle,numpy as np,soundfile as sf
from pathlib import Path
from multiprocessing import Pool
B=Path.home()/"leadsheet-bench/strings"; sys.path.insert(0,str(B/"repo"))
from benchmark import catalog,tabs
from clips import clip,attack,SR,salience,spec,LONG,_l
from many import over,near
def one(s):
    g=B/"stems"/f"{s.id}.pkl"; f=B/"stems"/f"{s.id}.flac"
    if not (g.exists() and f.exists()): return None
    G=pickle.load(open(g,"rb")); why={}; info=dict(score=G["score"],tight=G["tight"],why=why); no=lambda k:why.__setitem__(k,why.get(k,0)+1)
    try: tab=tabs.read(catalog.tab_of(s.id))
    except Exception as e: no("unreadable"); return s.id,info,[]
    if G["score"]<.5 or G["tight"]<.35: no("song doesn't line up"); return s.id,info,[]
    y,sr=sf.read(f,dtype="float32"); assert sr==SR
    at=lambda t:np.interp(t,G["tab"],G["audio"]); main=tabs.main_guitar(tab); loud=20*np.log10(np.sqrt(np.mean(y**2))+1e-9)
    T=[t for t in tab.tracks if any(t.tuning) and t.notes and "Chords" not in t.name and (t.program is None or 24<=t.program<=31)]; X=np.array([(at(n.start),at(n.end),n.midi,k,n.string,n.fret) for k,t in enumerate(T) for n in t.notes]); out=[]
    if not len(X): return s.id,info,[]
    for k,tr in enumerate(T):
        if len(tr.tuning)!=6: continue
        seen={}
        for n in tr.notes:
            t,e=at(n.start),at(n.end); no("notes")
            if e-t<.1 or not 0<=n.fret<=19: no("short"); continue
            o=np.minimum(X[:,1],min(e,t+.2))-np.maximum(X[:,0],t-.03)>.03; mine=X[:,3]==k; same=X[:,2]==n.midi
            if (o&same&((X[:,4]!=n.string)|(X[:,5]!=n.fret))).any(): no("same pitch elsewhere too"); continue
            band=len({int(m) for m in X[o&~mine&~same&~np.isin(X[:,2],X[o&mine,2]),2]}); oth=sorted({int(m) for m in X[o&~same,2]}); N=len(oth)+1
            if N>MOST: no("too many at once"); continue
            if seen.get((n.string,n.fret,N),0)>=((30 if not band else 12) if N<=3 else 12): no("enough of it"); continue
            t2,r=attack(y,t,n.midi)
            if r<(4 if N==1 else 3): no("no attack"); continue
            P,M,q=clip(y,t2,n.midi)
            if q["level"]<loud-35: no("faint"); continue
            S=spec(y,t2+.12,LONG,_l); al=np.arange(36,89); sa=salience(S,al); me=salience(S,np.array([n.midi]))[0]; free=~np.isin(al,[n.midi,*oth]); rel=float(me/(sa[free].max()+1e-9))
            if rel<(1 if N==1 or band else .85) or (N==1 and q["share"]<.45): no("not clear"); continue
            seen[n.string,n.fret,N]=seen.get((n.string,n.fret,N),0)+1; st=np.flatnonzero(np.abs(X[:,0]-t)*mine+(~mine)*9<=.03)
            out.append((P,M,over(n.midi,oth),near(n.midi,oth),n.midi,n.string,n.fret,n.midi-n.fret-tr.tuning[n.string],tuple(tr.tuning),t2,e-t,q["off"],q["share"],r,rel,tr.program or -1,tr is main,n.start,k,N,int(st.min()),len(st),band))
    if out:
        m=np.median([o[11] for o in out]); keep=[o for o in out if abs(o[11]-m)<=30]; why["out of tune"]=len(out)-len(keep); out=keep
    why["kept"]=len(out); return s.id,info,out
MOST=int(os.environ.get("MOST","3"))
NAMES=("P","M","O","near","pitch","string","fret","capo","tuning","t","dur","off","share","rise","rel","program","main","start","track","n","stroke","size","band")
if __name__=="__main__":
    S=catalog.train_songs(); by={s.id:s for s in S}
    with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 12) as p: R=[r for r in p.imap(one,S) if r]
    tot={}
    for _,f,_o in R:
        for q,v in f["why"].items(): tot[q]=tot.get(q,0)+v
    print(len(R),"songs,",sum(bool(o) for *_,o in R),"give notes",tot)
    X=[(i,by[i].artist,by[i].genre,*o) for i,_,O in R for o in O]
    np.savez(sys.argv[1],song=np.array([x[0] for x in X]),artist=np.array([x[1] for x in X]),genre=np.array([x[2] for x in X]),**{q:np.stack([x[j] for x in X]) if j<7 else np.array([x[j] for x in X]) for j,q in enumerate(NAMES,3)})
    s,n=np.array([x[8] for x in X]),np.array([x[22] for x in X]); print(len(X),"clips"); [print(k,"at once: by string EADGBe",np.bincount(s[n==k],minlength=6)) for k in range(1,MOST+1)]
    for i,f,o in R: print("  %-46s fit %5.1f tight %4.2f kept %5d of %5d"%(i,f["score"],f["tight"],len(o),f["why"].get("notes",0)))
