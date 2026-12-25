"""stems.py for the songs named: newstems.py ID..."""
import sys; ids=set(sys.argv[1:]); sys.argv=["stems.py","0","1"]
from pathlib import Path
sys.path.insert(0,str(Path.home()/"leadsheet-bench/strings/repo"))
from benchmark import catalog
real=catalog.train_songs; catalog.train_songs=lambda:[s for s in real() if s.id in ids]
exec(open("stems.py").read())
