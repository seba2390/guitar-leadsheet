"""Songs whose every string is certain, and that sound as ours do: a passage of a SynthTab tab, played on recorded electric guitars
(Guitar-TECHS, single notes of every string and fret, plugged in directly), on made-up strings (synth.py) or by GuitarSet's players,
through a random amplifier and room, often with a second guitar, over a real band without its guitar, and then taken out of the mix
again by the engine's own separator. The clips are cut as songs.py cuts them.
band.py back I N | band.py make FIRST LAST | band.py pack OUT.npz"""
import os
os.environ["OMP_NUM_THREADS"]=os.environ.get("THREADS","3")
import sys,time,json,zlib,subprocess,tempfile,numpy as np,soundfile as sf
from pathlib import Path
from scipy.signal import resample_poly,lfilter,butter,fftconvolve
B=Path.home()/"leadsheet-bench/strings"; sys.path.insert(0,str(B/"repo"))
from clips import clip,attack,SR,salience,spec,LONG,_l
from many import over,near
import synth
BK=B/"band/back"; OUT=B/"band/clips"; SEC=90; OPEN=np.array([40,45,50,55,59,64])
def net():
    import torch
    from leadsheet.sound import separate as S
    torch.set_num_threads(int(os.environ.get("THREADS","3"))); (n,),_=S._separator("htdemucs_6s"); return torch,S,n
def split(y,keep):
    """y: 2 x samples. The named sources of the engine's six-source model, added up"""
    torch,S,n=split.net; y=torch.from_numpy(y.astype(np.float32)); m,s=y.mean(0).mean(),y.mean(0).std()+1e-8; this=torch.tensor([[float(x in keep) for x in n.sources]]); return (S._overlapped(n,(y-m)/s,this,"cpu",1)[0]*s).numpy()
def back(I,N):
    """the band without guitar, from the train songs' recordings"""
    from benchmark import catalog,recordings
    BK.mkdir(parents=True,exist_ok=True); split.net=net()
    for s in catalog.train_songs():
        a=recordings.audio_of(s.id); f=BK/f"{s.id}.flac"
        if zlib.crc32(s.id.encode())%N!=I or a is None or f.exists(): continue
        t=time.time()
        with tempfile.TemporaryDirectory(dir=B/"band") as d:
            subprocess.run(["ffmpeg","-loglevel","error","-y","-ss","40","-t",str(SEC+2),"-i",str(a),"-ac","2","-ar",str(SR),f"{d}/x.wav"],check=True); y,_=sf.read(f"{d}/x.wav",dtype="float32",always_2d=True)
        if len(y)<60*SR: continue
        z=split(y.T,("drums","bass","vocals","piano")); sf.write(f,z.T/max(1,np.abs(z).max()),SR); print(s.id,round(time.time()-t),"s",flush=True)
class Techs:
    """one player's guitar: a recording of every string and fret"""
    def __init__(s,p):
        import mido
        d=B/f"techs/x/{p}_singlenotes/{p}_singlenotes"; y,sr=sf.read(d/"audio/directinput/directinput_allsinglenotes.wav",dtype="float32",always_2d=True); y=y[:,np.abs(y).max(0).argmax()]; y=resample_poly(y,147,160).astype(np.float32); m=mido.MidiFile(d/"midi/midi_allsinglenotes.mid"); s.n={}; tempo=next((x.tempo for t in m.tracks for x in t if x.type=="set_tempo"),500000)
        for tr in m.tracks:
            if tr.name not in "EADGBe" or not tr.name: continue
            q="EADGBe".index(tr.name); T=0
            for x in tr:
                T+=x.time
                if x.type=="note_on" and x.velocity>0:
                    t=mido.tick2second(T,m.ticks_per_beat,tempo); a,r=attack(y,t+.02,x.note,.15); f=x.note-OPEN[q]
                    if r>3 and 0<=f<=22: z=y[int((a-.004)*SR):int((a+3.4)*SR)].copy(); s.n.setdefault((q,f),z/(np.sqrt(np.mean(z[:6000]**2))+1e-9))
    def __call__(s,q,f,r): return s.n.get((q,f))
class Made:
    def __init__(s,r):
        while True:
            s.G=synth.guitar(r)
            if r.random()<.75 or s.G["kind"]!="electric": break
        s.G["open"]=OPEN.copy(); s.c={}
    def __call__(s,q,f,r):
        L=s.c.setdefault((q,f),[])
        if len(L)<2: L.append(synth.string(s.G,q,f,int(1.7*SR),0,r)[0].astype(np.float32))
        return L[r.integers(len(L))]
def passage(r):
    """notes (start, string, fret) of some 90 seconds of a tab, often from high up the neck"""
    z=passage.z; best=None
    for _ in range(int(r.choice([2,8,20]))):
        while True:
            k=int(r.integers(len(z[3])-1)); a,b=z[3][k],z[3][k+1]; i=int(r.integers(a,max(a+1,b-120))); j=i+np.searchsorted(z[0][i:b],z[0][i]+SEC-3); t,p,s=z[0][i:j]-z[0][i],z[1][i:j].astype(int),z[2][i:j].astype(int)
            if 60<len(t)<1400: break
        f=p-OPEN[s]
        if r.random()<.35 and (f==0).mean()<.05: u=int(r.integers(1-min(f[f>0].min(),1),max(1,20-f.max()))); keep=f>0; t,s,f=t[keep],s[keep],f[keep]+u
        c=(f>=8).mean()
        if best is None or c>best[0]: best=(c,t,s,f)
    return best[1:]
def play(g,t,s,f,r):
    """(sound, rows of start, end, midi, string, fret)"""
    n=SEC*SR; y=np.zeros(n+4*SR,np.float32); R=[]; soft=r.uniform(0,3); let=r.random()<.4
    for i in range(len(t)):
        j=np.flatnonzero((s[i+1:]==s[i])&(t[i+1:]>t[i]+.02)); e=t[i+1+j[0]] if len(j) else t[i]+2.5; later=t[t>t[i]+.04]
        if not let and len(later): e=min(e,max(later[0]+r.uniform(-.01,.05),t[i]+.09))
        x=g(int(s[i]),int(f[i]),r)
        if x is None: continue
        a=int((t[i]+.5+r.normal(0,.004))*SR); m=min(int((e-t[i])*SR),len(x),n-a)
        if m<int(.07*SR): continue
        w=np.ones(m,np.float32); q=min(int(.012*SR),m); w[-q:]=np.linspace(1,0,q); y[a:a+m]+=x[:m]*w*10**(r.normal(0,soft)/20); R.append((a/SR,(a+m)/SR,OPEN[s[i]]+f[i],s[i],f[i]))
    return y[:n],np.array(R)
def guitarset(r):
    d=[x for x in sorted((Path.home()/"leadsheet-bench/repo/bench/data/guitarset/tracks").iterdir())]; who=d[r.integers(len(d))].name[:2]; d=[x for x in d if x.name[:2]==who]; y=np.zeros(0,np.float32); R=[]
    while len(y)<SEC*SR*.8:
        x=d[r.integers(len(d))]; z,_=sf.read(x/"audio.wav",dtype="float32",always_2d=True); z=z.mean(1); a=len(y)/SR; R+=[(n["start"]+a,n["end"]+a,n["pitch"],n["string"],n["fret"]) for n in json.loads((x/"truth.json").read_text())["notes"]]; y=np.r_[y,z]
    y=np.r_[y,np.zeros(max(0,SEC*SR-len(y)),np.float32)][:SEC*SR]; R=np.array([q for q in R if q[1]<SEC-.3]); return y/(np.sqrt(np.mean(y**2))+1e-9),R
def amp(y,kind,r):
    """the sound a guitar gets: eq, drive, cabinet, room"""
    y=y/(np.quantile(np.abs(y[::20]),.97)+1e-9)
    if kind!="acoustic":
        d=int(r.choice(4,p=[.35,.25,.2,.2])); gain=[0,r.uniform(.3,1.2),r.uniform(1.5,6),r.uniform(6,40)][d]
        if d: b=butter(1,[r.uniform(60,250),r.uniform(2500,9000)],"band",fs=SR); y=lfilter(*b,y)*.6+y*.4; y=np.tanh(gain*y+r.uniform(0,.25)*(d>1))/np.tanh(gain); y=y-y.mean()
        y=lfilter(*butter(3 if d>1 else 1,r.uniform(3300,7000) if d>1 else r.uniform(5000,14000),"low",fs=SR),y)
    n=2048; h=np.interp(np.log(np.linspace(40,SR/2,n//2+1)),np.linspace(np.log(40),np.log(SR/2),12),r.normal(0,4,12)); y=fftconvolve(y,np.fft.fftshift(np.fft.irfft(10**(h/20)))*np.hanning(n),"same")
    if r.random()<.65: m=int(SR*r.uniform(.1,.6)); w=r.normal(0,1,m)*np.exp(-np.arange(m)/m*6); w*=r.uniform(.05,.4)/np.sqrt((w**2).sum()); w[0]+=1; y=fftconvolve(y,w)[:len(y)]
    return (y/(np.sqrt(np.mean(y**2))+1e-9)).astype(np.float32)
def one(seed):
    from fractions import Fraction
    f_=OUT/f"{seed}.npz"
    if f_.exists(): return
    r=np.random.default_rng([77,seed]); T0=time.time(); kind=str(r.choice(["techs","made","guitarset"],p=[.42,.43,.15])); notes=[]
    def guitar(k):
        if k=="guitarset": y,R=guitarset(r); return amp(y,"acoustic",r),R
        g=one.techs[r.integers(len(one.techs))] if k=="techs" else Made(r); y,R=play(g,*passage(r),r); return amp(y,"electric" if k=="techs" or g.G["kind"]=="electric" else "acoustic",r),R
    y,R=guitar(kind); up=int(r.choice([-4,-3,-2,-1,0,1,2],p=[.06,.08,.12,.17,.37,.12,.08])); fast=1.; Y=[y]; X=[np.c_[R,np.zeros(len(R))]]
    if r.random()<.35: y2,R2=guitar(str(r.choice(["techs","made"]))); Y.append(y2*10**(r.uniform(-12,-2)/20)); X.append(np.c_[R2,np.ones(len(R2))])
    if up: q=Fraction(2**(-up/12)).limit_denominator(120); Y=[resample_poly(v,q.numerator,q.denominator).astype(np.float32) for v in Y]; fast=q.denominator/q.numerator
    X=np.concatenate(X); X[:,:2]/=fast; X[:,2]+=up; n=min(len(Y[0]),SEC*SR); b=sorted(BK.glob("*.flac")); bk=b[r.integers(len(b))]; z,_=sf.read(bk,dtype="float32",always_2d=True); z=z[:n].T; n=z.shape[1]; pan=[r.uniform(-.5,.5)*(r.random()<.6) for _ in Y]; g=sum(np.stack([v[:n]*np.sqrt(.5-p/2),v[:n]*np.sqrt(.5+p/2)]) for v,p in zip(Y,pan)); lv=r.uniform(-10,4); g=g/(np.sqrt(np.mean(g**2))+1e-9)*(np.sqrt(np.mean(z**2))+1e-3)*10**(lv/20); mix=g+z; mix/=max(1,np.abs(mix).max()/.98); s=split(mix,("guitar",)).mean(0); T1=time.time()
    X=X[X[:,1]<n/SR-.4]; loud=20*np.log10(np.sqrt(np.mean(s**2))+1e-9); seen={}; out=[]; mine=X[:,5]==0; tuning=OPEN+up
    for i in np.flatnonzero(mine):
        t,e,m,st,fr,_=X[i]; m,st,fr=int(m),int(st),int(fr)
        if e-t<.09 or fr>19: continue
        o=np.minimum(X[:,1],min(e,t+.2))-np.maximum(X[:,0],t-.03)>.03; same=X[:,2]==m
        if (o&same&(X[:,3]!=st)).any(): continue
        oth=sorted({int(q) for q in X[o&~same,2]}); N=len(oth)+1; band=len({int(q) for q in X[o&~mine&~same&~np.isin(X[:,2],X[o&mine,2]),2]})
        if N>6 or seen.get((st,fr,N),0)>=5: continue
        t2,rise=attack(s,t,m)
        if rise<(4 if N==1 else 3): continue
        P,M,q=clip(s,t2,m)
        if q["level"]<loud-35: continue
        S=spec(s,t2+.12,LONG,_l); al=np.arange(36,89); sa=salience(S,al); me=salience(S,np.array([m]))[0]; rel=float(me/(sa[~np.isin(al,[m,*oth])].max()+1e-9))
        if rel<(1 if N==1 or band else .85) or (N==1 and q["share"]<.45): continue
        seen[st,fr,N]=seen.get((st,fr,N),0)+1; out.append((P,M,over(m,oth),near(m,oth),m,st,fr,tuning,N,rel,rise,q["share"]))
    if out: np.savez(f_,kind=kind,back=bk.stem,level=lv,**{k:np.stack([x[j] for x in out]) if j in(0,1,2,3,7) else np.array([x[j] for x in out]) for j,k in enumerate(("P","M","O","near","pitch","string","fret","tuning","n","rel","rise","share"))})
    print(seed,kind,f"{len(out)} clips of {mine.sum()} notes, level {lv:.0f} dB, fret 10+ {sum(x[6]>=10 for x in out)}, played {T1-T0:.0f} s, all {time.time()-T0:.0f} s",flush=True)
def pack(out):
    L=[np.load(f) for f in sorted(OUT.glob("*.npz"))]; c=lambda k:np.concatenate([x[k] for x in L]); np.savez(out,song=np.repeat(np.arange(len(L)),[len(x["pitch"]) for x in L]),kind=np.repeat([str(x["kind"]) for x in L],[len(x["pitch"]) for x in L]),**{k:c(k) for k in("P","M","O","near","pitch","string","fret","tuning","n","rel","rise","share")}); f=c("fret"); print(len(L),"songs",len(f),"clips, by string",np.bincount(c("string")),"fret 10+ %.2f"%(f>=10).mean(),"at once",np.bincount(c("n")))
if __name__=="__main__":
    if sys.argv[1]=="back": back(int(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=="pack": pack(sys.argv[2])
    else:
        OUT.mkdir(parents=True,exist_ok=True); z=np.load(B/"synthtab/pack.npz"); passage.z=[z[k] for k in("t","pitch","string","at")]; one.techs=[Techs("P1"),Techs("P2")]; print("recorded notes",[len(t.n) for t in one.techs],flush=True); split.net=net()
        for s in range(int(sys.argv[2]),int(sys.argv[3])): one(s)
