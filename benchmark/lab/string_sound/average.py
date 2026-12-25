"""average.py NEW A B: two networks' opinions averaged"""
import sys,numpy as np
from pathlib import Path
F=Path("full"); new,*old=sys.argv[1:]
for f in F.glob(f"*.{old[0]}.npy"): k=f.name[:-len(old[0])-5]; np.save(F/f"{k}.{new}.npy",np.mean([np.load(F/f"{k}.{o}.npy") for o in old],0))
