"""Notes made up from the physics of strings, so that the string is certain and every kind of guitar comes up: string sets
from light to heavy, steel, wound and nylon, scale lengths, tunings, where it is picked and picked up, amplifiers from clean
to distorted, rooms, and what a separator leaves behind. One to four notes at once. synth.py FILE MANY SEED"""
import os
os.environ["OMP_NUM_THREADS"]="1"
import sys,numpy as np
from multiprocessing import Pool
from scipy.signal import lfilter,butter,fftconvolve
from clips import clip,SR
from many import over,near
OPEN=np.array([40,45,50,55,59,64]); IN=.0254; MANY=[float(x) for x in os.environ.get("SYNTH_MANY",".42,.28,.2,.1,0,0").split(",")]
# thickness in inches from the high e; how many are plain
ELECTRIC=[((9,11,16,24,32,42),3),((10,13,17,26,36,46),3),((9.5,11.5,16,24,34,44),3),((11,14,18,28,38,49),3),((10,13,17,30,42,52),3),((12,16,20,32,42,54),3),((12,16,24,32,42,52),2),((8,10,15,21,30,38),3),((11,15,22,30,40,50),2)]
ACOUSTIC=[((10,14,23,30,39,47),2),((11,15,22,32,42,52),2),((12,16,24,32,42,53),2),((13,17,26,35,45,56),2),((12,16,25,32,42,54),2)]
def guitar(r):
    kind=r.choice(["electric","acoustic","nylon"],p=[.68,.25,.07]); down=int(r.choice([0,0,0,0,0,-1,-1,-2,-2,-3,-4,-5,1])); op=OPEN+down; u=r.random()
    if u<.10: op=op-np.array([2,0,0,0,0,0])
    elif u<.13: op=op+np.array([-2,0,0,0,-2,-2])
    elif u<.16: op=op+np.array([-2,-2,0,0,0,-2])
    elif u<.18: op=op+np.array([-2,0,0,-1,-2,-2])
    L=r.uniform(.622,.652) if kind=="electric" else r.uniform(.628,.652); f=440*2**((op-69)/12)
    if kind=="nylon":
        d=np.array([.71,.82,1.02])[::-1]*1e-3; mu=np.r_[r.normal([6.5,3.7,2.0],[.4,.25,.12])*1e-3,1140*np.pi*d**2/4]; EI=np.r_[r.uniform(.15,.5,3)*1e-5,4.5e9*np.pi*d**4/64]*r.uniform(.8,1.3); wound=np.array([1,1,1,0,0,0],bool)
    else:
        (g,plain)=(ELECTRIC if kind=="electric" else ACOUSTIC)[r.integers(9 if kind=="electric" else 5)]; d=np.array(g[::-1])*1e-3*IN; wound=np.arange(6)<6-plain; core=np.where(wound,d*np.where(d>.9e-3,r.uniform(.355,.42),np.where(d>.7e-3,r.uniform(.41,.48),r.uniform(.5,.58))),d)
        mu=7850*np.pi*core**2/4+np.where(wound,r.uniform(8200,8900)*np.pi*(d**2-core**2)/4*r.uniform(.74,.82),0); EI=2.02e11*np.pi*core**4/64*np.where(wound,r.uniform(1.0,1.35),1)
    T=(2*L*f)**2*mu; B0=np.pi**2*EI/(T*L**2)*r.normal(1,.05,6).clip(.8,1.2)
    return dict(kind=kind,open=op,L=L,B=B0,wound=wound,pick=r.uniform(.03,.2),pu=[r.uniform(.03,.07),r.uniform(.08,.17)][:1+int(r.random()<.5)],mix=r.uniform(.2,1),b1=r.uniform(.4,2.5),b2=10**r.uniform(-7.6,-6.2),soft=r.uniform(0,1.1),off=r.normal(0,7),body=[(r.uniform(90,400),r.uniform(3,15),r.uniform(0,10)) for _ in range(5)])
def string(G,s,fret,n,at,r,ring=False):
    """n samples of string s, picked at sample `at`"""
    m=G["open"][s]+fret; f0=440*2**((m+(G["off"]+r.normal(0,4))/100-69)/12); L=G["L"]*2**(-fret/12); B=G["B"][s]*2**(fret/6); k=np.arange(1,int(min(70,15000/f0))+1); fk=k*f0*np.sqrt((1+B*k*k)/(1+B)); fk,k=fk[fk<15500],k[fk<15500]
    a=np.abs(np.sin(np.pi*k*min(G["pick"]*r.uniform(.8,1.25)/L,.5)))/k**(.35+G["soft"]*r.uniform(.7,1.2))
    if G["kind"]=="electric": a=a*np.abs(np.sin(np.pi*k*min(G["pu"][0]/L,.5))+(G["mix"]*np.sin(np.pi*k*min(G["pu"][-1]/L,.5)) if len(G["pu"])>1 else 0))+1e-4
    else:
        g=np.zeros(len(k))
        for c,w,h in G["body"]: g+=h/(1+((fk-c)/(w*8))**2)
        a=a*10**((g+np.interp(np.log(fk),np.linspace(4,10,12),r.normal(0,4,12)))/20)
    dec=G["b1"]*(1.5 if fret else 1)*r.uniform(.7,1.5)+G["b2"]*fk**2*(1.6 if G["wound"][s] else 1)*r.uniform(.7,1.4)
    if r.random()<.12: dec=dec+r.uniform(5,25)+fk*r.uniform(0,.02)   # damped by the palm
    N=n-at; t=np.arange(N)/SR; bend=r.uniform(0,9)*np.exp(-t/r.uniform(.03,.12))
    if r.random()<.15: bend=bend+r.uniform(4,35)*(1-np.cos(2*np.pi*r.uniform(4,7)*t))/2*np.minimum(t/.15,1)
    ph=2*np.pi*np.cumsum(2**(bend/1200))/SR; wob=r.uniform(0,.3,len(k)); x=np.zeros(N)
    for f,q,z,w,p in zip(fk,a,dec,wob,r.uniform(0,6.28,len(k))): x+=q*np.exp(-z*t)*(1+w*np.sin(2*np.pi*r.uniform(.5,3)*t+p))*np.sin(f*ph+p*(r.random()<.5))
    x*=np.minimum(t/r.uniform(.0005,.004),1); e=int(r.uniform(.002,.012)*SR); x[:e]+=r.normal(0,1,e)*np.hanning(2*e)[e:]*np.abs(x).max()*r.uniform(0,.5); y=np.zeros(n); y[at:]=x/(np.sqrt(np.mean(x[:4000]**2))+1e-9); return y,m
def chord(G,r):
    """strings and frets one hand can hold"""
    n=int(r.choice(6,p=MANY))+1
    while True:
        s=np.sort(r.choice(6,n,replace=False)); low=int(r.choice([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16])); f=low+r.integers(0,5,n)
        if r.random()<.35: f=np.where(r.random(n)<.4,0,f)
        if len({int(x) for x in G["open"][s]+f})==n and f.max()<=19: return s,f
def made(seed):
    r=np.random.default_rng(seed); G=guitar(r); out=[]; n=int(.62*SR); at=int(.16*SR)
    drive=0 if G["kind"]!="electric" else r.choice([0,1,2,3],p=[.4,.2,.2,.2]); gain=[0,r.uniform(.3,1),r.uniform(1,5),r.uniform(5,40)][drive]; eq=butter(1,[r.uniform(60,250),r.uniform(2500,9000)],"band",fs=SR); cab=butter(3 if drive>1 else 1,r.uniform(3500,7000) if drive>1 else r.uniform(5000,14000),"low",fs=SR)
    ir=r.normal(0,1,int(r.uniform(.05,.4)*SR)); ir*=np.exp(-np.arange(len(ir))/SR/r.uniform(.02,.12)); ir/=np.sqrt((ir**2).sum()); wet=r.uniform(0,.45)*(r.random()<.7)
    for _ in range(8):
        s,f=chord(G,r); same=r.random()<.65; x=np.zeros(n); M=[]
        for j,(a,b) in enumerate(zip(s,f)):
            early=0 if same or j==0 else r.integers(0,at); y,m=string(G,a,b,n,at-early+int(r.uniform(0,.02)*SR*(j>0)),r); x+=y*10**(r.normal(0,4)/20)*(.6 if early else 1); M.append(int(m))
        if r.random()<.5: # the note before, dying away
            a=r.integers(6); y,m=string(G,a,int(r.integers(0,16)),n,0,r); x+=y*r.uniform(0,.5)*np.where(np.arange(n)<at,1,np.exp(-(np.arange(n)-at)/SR/r.uniform(.003,.05)))
        if drive: x=lfilter(*eq,x)*.6+x*.4; x=np.tanh(gain*x+r.uniform(0,.3)*(drive>1))/np.tanh(gain); x=x-x.mean()
        x=lfilter(*cab,x)
        if wet: x=x+wet*fftconvolve(x,ir)[:n]
        lv=np.sqrt(np.mean(x[at:at+8000]**2))+1e-9; z=np.cumsum(r.normal(0,1,n)); z=z-lfilter([.002],[1,-.998],z); w=r.normal(0,1,n); x=x/lv+(z/(z.std()+1e-9)*r.uniform(0,1)+w*r.uniform(0,.5))*10**(-r.uniform(18,55)/20)
        if r.random()<.35: # a separator's holes
            F=1024; pad=np.pad(x,F); W=np.hanning(F); K=[np.fft.rfft(pad[i:i+F]*W) for i in range(0,len(pad)-F,F//4)]; K=np.array(K); mg=np.abs(K); K=K*(mg/(mg+np.median(mg,1,keepdims=True)*r.uniform(0,3)+1e-9))*(r.random((len(K)//4+1,33)).repeat(4,0)[:len(K)].repeat(16,1)[:,:F//2+1]>r.uniform(0,.12)); y=np.zeros(len(pad))
            for i,q in zip(range(0,len(pad)-F,F//4),K): y[i:i+F]+=np.fft.irfft(q)*W
            x=y[F:F+n]/1.5
        x=(x/(np.abs(x).max()+1e-9)*.5).astype(np.float32); t=at/SR+r.normal(0,.008)
        for j in range(len(s)):
            if not same and j: continue
            oth=sorted(M[:j]+M[j+1:]); P,Mm,k=clip(x,t,M[j])
            if k["share"]<(.3 if len(s)==1 else .05): continue
            out.append((P,Mm,over(M[j],oth),near(M[j],oth),M[j],int(s[j]),G["open"],len(s),drive if G["kind"]=="electric" else 4+(G["kind"]=="nylon")))
    return out
if __name__=="__main__":
    many,seed=int(sys.argv[2]),int(sys.argv[3])
    with Pool(int(sys.argv[4]) if len(sys.argv)>4 else 8) as p: X=[o for L in p.imap_unordered(made,range(seed*10**6,seed*10**6+many),chunksize=8) for o in L]
    np.savez(sys.argv[1],**{k:np.stack([x[j] for x in X]) for j,k in enumerate(("P","M","O","near","pitch","string","open","n","kind"))}); print(len(X),"notes",np.bincount([x[7] for x in X]),"strings",np.bincount([x[5] for x in X]),"kinds",np.bincount([x[8] for x in X]))
