"""The engine's own notes of the recordings, with everything the string choice is made from, and a clip of each.
found.py OUT SPLIT [SONG...] (from a folder with leadsheet/ and benchmark/, after benchmark.run has heard the songs): OUT/<id>.npz
  start, end, pitch: what the engine found, in the order it hands them to the string choice
  heard, cost: what FretNet and the engine's fingering network (that never saw the artist) make of the strings
  string: the tab's string, -1: not a note of the tab's main guitar;  strings, by: the open strings and how far they are moved
  P, M, O, near, n, rise, rel, share, level: the clip, as in full.py"""
import os
for v in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ.setdefault(v,"1")
import sys,time,traceback,numpy as np
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0,os.getcwd()); sys.path.insert(0,str(Path(__file__).resolve().parent))
OUT=Path(sys.argv[1]); SPLIT=sys.argv[2]; JOBS=int(os.environ.get("JOBS","2"))
def cuts(y,a,z,p):
    from clips import clip,attack,salience,spec,LONG,_l
    from many import over,near
    out=[]
    for i in range(len(p)):
        o=np.minimum(z,min(max(z[i],a[i]+.05),a[i]+.15))-np.maximum(a,a[i]-.03); w=sorted({int(q) for q in p[(o>.03)&(p!=p[i])]})
        t,r=attack(y,a[i],p[i]); P,M,q=clip(y,t,p[i]); S=spec(y,t+.12,LONG,_l); al=np.arange(36,89); free=~np.isin(al,[p[i],*w]); rel=float(salience(S,np.array([p[i]]))[0]/(salience(S,al)[free].max()+1e-9)); out.append((P,M,over(p[i],w),near(p[i],w),len(w)+1,r,rel,q["share"],q["level"]))
    return {n:np.stack([o[j] for o in out]) if j<4 else np.array([o[j] for o in out]) for j,n in enumerate(("P","M","O","near","n","rise","rel","share","level"))}
def one(sid):
    import threading,torch,librosa
    from leadsheet import engine
    from leadsheet.sound import features
    from benchmark import run,score,catalog,tabs
    torch.set_num_threads(2)
    f=OUT/f"{sid}.npz"
    if f.exists(): return sid,"there"
    t=time.time()
    try:
        song=next(s for s in catalog.load() if s.id==sid); (run.RUNS/sid).mkdir(parents=True,exist_ok=True); tab,fit,tight=run.lined_up(sid); main=tabs.main_guitar(tab)
        if tight<score.TIGHT or main is None or len(main.tuning)!=6: return sid,f"no use: tight {tight:.2f}"
        got={}; real,listen=engine._string_costs,engine.listen
        def costs(notes,frets,options,strings):
            c=real(notes,frets,options,strings); got.update(notes=[dict(n) for n in notes],heard=np.array([engine.fretnet.string_costs(n,frets,strings) for n in notes]),cost=c,strings=np.array(strings)); return c
        def ears(mix,guitar,out,options,fresh=False,alone=None): got["wav"]=str(alone or guitar); return listen(mix,guitar,out,options,fresh,alone)
        engine._string_costs,engine.listen=costs,ears
        run.separating=run.separating or threading.Semaphore(1)
        try: result=score.view(run.analyze(sid,{**{k:str(m) for k,m in run.models(song).items()},**run.known(tab)}))
        finally: engine._string_costs,engine.listen=real,listen
        N=got["notes"]; op=score.opens(main); by=op[2]-got["strings"][2]; when=run.heard_when(sid,fit); S=np.full(len(N),-1); L=[{"start":n["start"],"pitch":n["pitch"]+by,"i":i} for i,n in enumerate(N)]
        for a,b in score.match(when,main.notes,L): S[b["i"]]=a.string
        y,_=librosa.load(got["wav"],sr=44100,mono=True); a,z,p=(np.array([n[k] for n in N]) for k in("start","end","pitch")); q=cuts(y,a,z,p+by)
        np.savez(f,start=a,end=z,pitch=p,heard=got["heard"],cost=got["cost"],strings=got["strings"],by=by,string=S,artist=song.artist,**q)
        return sid,f"{len(N)} notes, {(S>=0).mean():.2f} the main guitar's, by {by}, {time.time()-t:.0f} s"
    except Exception: return sid,"FAILED "+traceback.format_exc()[-600:]
if __name__=="__main__":
    from benchmark import catalog,run
    OUT.mkdir(parents=True,exist_ok=True); ks=sys.argv[3:] or [s.id for s in catalog.load() if s.split==SPLIT and (run.RUNS/s.id/"feat_guitarnet.npz").exists()]
    with Pool(JOBS) as p:
        for k,m in p.imap_unordered(one,ks): print(k,m,flush=True)
