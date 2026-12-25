"""The guitar of each song by itself, and where in the recording each moment of the tab is. stems.py I N: every Nth song"""
import sys,pickle,subprocess,time,os
from pathlib import Path
B=Path.home()/"leadsheet-bench/strings"; sys.path.insert(0,str(B/"repo"))
import torch; torch.set_num_threads(4)
from benchmark import align,catalog,recordings,tabs
from leadsheet.sound import separate
I,N=int(sys.argv[1]),int(sys.argv[2]); out=B/"stems"; out.mkdir(exist_ok=True)
import zlib
todo=[s for s in catalog.train_songs() if zlib.crc32(s.id.encode())%N==I and catalog.tab_of(s.id) and recordings.audio_of(s.id)]
for s in todo:
    f=out/f"{s.id}.flac"; g=out/f"{s.id}.pkl"
    if f.exists() and g.exists(): continue
    try:
        t=time.time(); wav=out/f"{s.id}.mix.wav"; gw=out/f"{s.id}.guitar.wav"
        separate.extract_audio(recordings.audio_of(s.id),wav)
        if not g.exists():
            tab=tabs.read(catalog.tab_of(s.id)); fit=align.align(tab,str(wav)); new,tight=align.refine(tab,str(wav),fit); pickle.dump(dict(tab=new.tab,audio=new.audio,score=fit.score,tight=tight,match=fit.match),open(g,"wb"))
        if not f.exists():
            separate._only_guitar(wav,gw,"cpu"); subprocess.run(["ffmpeg","-loglevel","error","-y","-i",str(gw),"-ac","1",str(f)],check=True)
        print(s.id,round(time.time()-t),"s",flush=True)
    except Exception as e: print("FAILED",s.id,repr(e)[:200],flush=True)
    finally:
        for w in(wav,gw): w.unlink(missing_ok=True)
