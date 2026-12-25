"""One note of a recording as a picture of its overtones: for each of them how loud it is at and just beside where it
should be, in the moments around the attack. A thick string stretches its overtones more than a thin one."""
import numpy as np
SR=44100; HARM=24; CENTS=np.arange(-40,81,6.); WHEN=(-.07,.035,.07,.11,.16,.22,.30); WIN=4096; PAD=16384; LONG=8192
hz=lambda m:440*2**((np.asarray(m,float)-69)/12)
_h=np.hanning(WIN); _l=np.hanning(LONG)
_e=np.geomspace(70,12000,49)
def spec(y,t,win=WIN,h=_h):
    a=int(round(t*SR))-win//2; x=np.zeros(win); lo,hi=max(a,0),min(a+win,len(y))
    if hi>lo: x[lo-a:hi-a]=y[lo:hi]
    return np.abs(np.fft.rfft(x*h,PAD))/h.sum()*2
def at(S,f):
    b=np.asarray(f)*PAD/SR; i=np.minimum(b.astype(int),len(S)-2); w=b-i
    return np.where(b<len(S)-1,S[i]*(1-w)+S[i+1]*w,0.)
K=np.arange(1,HARM+1)
def salience(S,midi,n=8):
    """how strongly each pitch sounds: the sum of its overtones, the higher ones counting less"""
    k=np.arange(1,n+1); f=hz(midi)[...,None]*k; best=np.max([at(S,f*2**(c/1200)) for c in(-20,0,20)],0)
    return (best**.5*.84**(k-1)).sum(-1)
def attack(y,t,midi,reach=.09):
    """(when the note's own overtones rise most near t, how many dB they rise there)"""
    T=t+np.arange(-reach,reach+.001,.012); f=hz(midi)*np.arange(1,7); E=[]
    for u in np.r_[T-.045,T+.045]:
        S=spec(y,u,2048,np.hanning(2048)); E.append(np.log10(np.max([at(S,f*2**(c/1200)) for c in(-25,0,25)],0)**2+1e-9).mean()*10)
    E=np.array(E); r=E[len(T):]-E[:len(T)]-6*np.abs(T-t)/reach*.5; i=int(r.argmax()); return float(T[i]),float(r[i])
def clip(y,t,midi):
    """(picture, envelope, what is known about how clear the note is)"""
    S=spec(y,t+.12,LONG,_l); f=hz(midi); c=np.arange(-60,61,4.); kk=np.arange(1,7)
    v=np.array([(at(S,f*kk*2**(x/1200))**.5*.8**kk).sum() for x in c]); off=float(c[v.argmax()]); f=f*2**(off/1200)
    F=f*K[:,None]*2**(CENTS/1200); P=np.stack([at(spec(y,t+w),F) for w in WHEN]+[at(S,F)]); top=P.max()+1e-9
    P=np.clip(20*np.log10(P/top+1e-9),-80,0)/80+1
    M=[]
    for s in(spec(y,t+WHEN[0]),spec(y,t+.05),S):
        b=(_e*PAD/SR).astype(int); M.append([s[a:max(z,a+1)].max() for a,z in zip(b,b[1:])])
    M=np.array(M); M=np.clip(20*np.log10(M/(M.max()+1e-9)+1e-9),-80,0)/80+1
    q=np.arange(36,89); sal=salience(S,q)
    peak=np.max([at(S,f*np.arange(1,41)*2**(x/1200)) for x in(-10,0,10,20,35)],0); band=S[int(60*PAD/SR):int(6000*PAD/SR)]
    near=np.zeros(len(S),bool); fr=np.arange(len(S))*SR/PAD
    for k in range(1,41):
        if k*f<6000: near|=np.abs(fr-k*f*(1+.00005*k*k))<max(16,.012*k*f)
    m=near[int(60*PAD/SR):int(6000*PAD/SR)]
    know=dict(off=off,rank=int((sal>salience(S,np.array([midi]))[0]*1.0001).sum()),share=float((band[m]**2).sum()/((band**2).sum()+1e-12)),level=float(20*np.log10(np.sqrt((S**2).sum())+1e-9)),margin=float(salience(S,np.array([midi]))[0]/(np.delete(sal,np.flatnonzero(np.abs(q-midi)<=0)).max()+1e-9)))
    return P.astype(np.float16),M.astype(np.float16),know
