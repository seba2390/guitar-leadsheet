"""The mixer's choice put through the engine's own placing (one hand for each stroke), without and with the two rules of
new_rules_to_try.md. final.py NAME...: full/mixed_NAME.npy, or 'engine' for the engine's own costs"""
import sys,pickle,numpy as np
from pathlib import Path
from multiprocessing import Pool
B=Path.home()/"leadsheet-bench/strings"; sys.path.insert(0,str(B/"repo"))
from leadsheet import tab_old as old
from leadsheet.guitar import tab as new
D=pickle.load(open("d.pkl","rb"))
def one(a):
    k,c=a; d=D[k]; N=[{"start":float(x),"end":float(y),"pitch":int(p),"i":i} for i,(x,y,p) in enumerate(zip(d["start"],d["end"],d["pitch"]))]; r=[(c.argmin(1)==d["string"]).mean()]
    for T in(old,new): pl={n["i"]:n["string"] for n in T.place(N,c,np.array(d["strings"]))}; r.append(np.mean([pl.get(i,-1)==s for i,s in enumerate(d["string"])]))
    return r
if __name__=="__main__":
    O={n:np.load(f"full/mixed_{n}.npy",allow_pickle=True).item() for n in sys.argv[1:] if n!="engine"}; ks=sorted(set.intersection(*[set(o) for o in O.values()]))
    O["engine"]={k:-D[k]["cost"] for k in ks}; base=None
    with Pool(8) as p:
        for n in["engine",*[x for x in O if x!="engine"]]:
            r=100*np.array(p.map(one,[(k,np.minimum(-O[n][k],60.)) for k in ks]))
            if base is None: base=r[:,1]; low=base<70
            print(f"{n:44s} note by note {r[:,0].mean():.2f}  one hand {r[:,1].mean():.2f}  with the rules {r[:,2].mean():.2f} | against the engine: up {(r[:,2]>base+.5).sum()} down {(r[:,2]<base-.5).sum()} | songs under 70%: {base[low].mean():.1f} -> {r[low,2].mean():.1f} ({low.sum()}) | worst {(r[:,2]-base).min():.1f}")
