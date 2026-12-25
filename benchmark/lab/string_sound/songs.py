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
VARY=int(os.environ.get("VARY","0")); CAP=int(os.environ.get("CAP","0"))  # VARY: another guitar made of each song, see vary()
def vary(y,r):
    """(the recording as another guitar would sound: played faster or slower, so tuned higher or lower by whole semitones,
    through another amplifier, perhaps driven a little, in another room; how many semitones; how much faster)"""
    from fractions import Fraction
    from scipy.signal import resample_poly,fftconvolve
    s=int(r.choice([-4,-3,-2,-1,1,2,3])); f=Fraction(2**(-s/12)).limit_denominator(120); y=resample_poly(y,f.numerator,f.denominator).astype(np.float32); n=2048; g=np.linspace(0,1,12); h=np.interp(np.log(np.linspace(40,SR/2,n//2+1)),np.linspace(np.log(40),np.log(SR/2),12),r.normal(0,5,12)); ir=np.fft.fftshift(np.fft.irfft(10**(h/20)))*np.hanning(n); y=fftconvolve(y,ir,"same").astype(np.float32)
    top=np.quantile(np.abs(y[::50]),.98)+1e-9
    if r.random()<.45: d=10**r.uniform(-.3,.7); y=np.tanh(y/top*d+.1)-np.tanh(.1); y=y/d*top
    if r.random()<.5: m=int(SR*r.uniform(.1,.5)); w=r.normal(0,1,m)*np.exp(-np.arange(m)/m*6); w*=r.uniform(.05,.3)/np.sqrt((w**2).sum()); w[0]+=1; y=fftconvolve(y,w)[:len(y)]
    return (y+r.normal(0,top*10**r.uniform(-4,-2.3),len(y))).astype(np.float32),s,float(f.denominator/f.numerator)
def one(s):
    g=B/"stems"/f"{s.id}.pkl"; f=B/"stems"/f"{s.id}.flac"
    if not (g.exists() and f.exists()): return None
    G=pickle.load(open(g,"rb")); why={}; info=dict(score=G["score"],tight=G["tight"],why=why); no=lambda k:why.__setitem__(k,why.get(k,0)+1)
    try: tab=tabs.read(catalog.tab_of(s.id))
    except Exception as e: no("unreadable"); return s.id,info,[]
    if G["score"]<.5 or G["tight"]<.35: no("song doesn't line up"); return s.id,info,[]
    y,sr=sf.read(f,dtype="float32"); assert sr==SR; up,fast=0,1.
    if VARY: y,up,fast=vary(y,np.random.default_rng([VARY,int(__import__("hashlib").md5(s.id.encode()).hexdigest()[:8],16)]))
    at=lambda t:np.interp(t,G["tab"],G["audio"])/fast; main=tabs.main_guitar(tab); loud=20*np.log10(np.sqrt(np.mean(y**2))+1e-9)
    T=[t for t in tab.tracks if any(t.tuning) and t.notes and "Chords" not in t.name and (t.program is None or 24<=t.program<=31)]; X=np.array([(at(n.start),at(n.end),n.midi+up,k,n.string,n.fret) for k,t in enumerate(T) for n in t.notes]); out=[]
    if not len(X): return s.id,info,[]
    for k,tr in enumerate(T):
        if len(tr.tuning)!=6: continue
        seen={}
        for n in tr.notes:
            t,e=at(n.start),at(n.end); no("notes")
            if e-t<.1 or not 0<=n.fret<=19: no("short"); continue
            o=np.minimum(X[:,1],min(e,t+.2))-np.maximum(X[:,0],t-.03)>.03; m=n.midi+up; mine=X[:,3]==k; same=X[:,2]==m
            if (o&same&((X[:,4]!=n.string)|(X[:,5]!=n.fret))).any(): no("same pitch elsewhere too"); continue
            band=len({int(z) for z in X[o&~mine&~same&~np.isin(X[:,2],X[o&mine,2]),2]}); oth=sorted({int(z) for z in X[o&~same,2]}); N=len(oth)+1
            if N>MOST: no("too many at once"); continue
            if seen.get((n.string,n.fret,N),0)>=(CAP or ((30 if not band else 12) if N<=3 else 12)): no("enough of it"); continue
            t2,r=attack(y,t,m)
            if r<(4 if N==1 else 3): no("no attack"); continue
            P,M,q=clip(y,t2,m)
            if q["level"]<loud-35: no("faint"); continue
            S=spec(y,t2+.12,LONG,_l); al=np.arange(36,89); sa=salience(S,al); me=salience(S,np.array([m]))[0]; free=~np.isin(al,[m,*oth]); rel=float(me/(sa[free].max()+1e-9))
            if rel<(1 if N==1 or band else .85) or (N==1 and q["share"]<.45): no("not clear"); continue
            seen[n.string,n.fret,N]=seen.get((n.string,n.fret,N),0)+1; st=np.flatnonzero(np.abs(X[:,0]-t)*mine+(~mine)*9<=.03)
            out.append((P,M,over(m,oth),near(m,oth),m,n.string,n.fret,n.midi-n.fret-tr.tuning[n.string],tuple(p+up for p in tr.tuning),t2,e-t,q["off"],q["share"],r,rel,tr.program or -1,tr is main,n.start,k,N,int(st.min()),len(st),band))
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
