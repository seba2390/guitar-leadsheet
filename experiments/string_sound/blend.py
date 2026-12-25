import sys,numpy as np
from final import D,one,Pool
import st
n=sys.argv[1]; O=np.load(f"full/mixed_{n}.npy",allow_pickle=True).item(); ks=sorted(O); E={k:np.minimum(D[k]["cost"],60) for k in ks}; M={k:np.minimum(-O[k],60) for k in ks}
if __name__=="__main__":
    with Pool(8) as p:
        base=100*np.array(p.map(one,[(k,E[k]) for k in ks]))[:,1]; low=base<70; keep={}
        for a in(0,.15,.3,.5,.7,1):
            r=100*np.array(p.map(one,[(k,(1-a)*E[k]+a*M[k]) for k in ks]))[:,2]; keep[a]=r; print(f"share of the mixer {a}: {r.mean():.2f} up {(r>base+.5).sum()} down {(r<base-.5).sum()} (by more than 3: {(r<base-3).sum()}) low songs {r[low].mean():.1f} worst {(r-base).min():.1f}")
    r=keep[1]; e=r-base; o=np.argsort(e); K={k:st.kind(np.array([D[k]["program"] or -1]))[0] for k in ks}
    for i in [*o[:14],*o[::-1][:16]]: k=ks[i]; q=np.load(f"full/{k}.npz"); print(f"{k:55s}{base[i]:5.0f} -> {r[i]:3.0f}  half {keep[.5][i]:3.0f}  {K[k]:10s} notes {len(q['n'])} clear {((q['rel']>.8)&(q['rise']>2)).mean():.2f} share {q['share'].mean():.2f} capo {D[k]['capo']} standard {D[k]['plain']}")
    kk=np.array([K[k] for k in ks]); [print(x,(kk==x).sum(),"songs: %.1f -> %.1f"%(base[kk==x].mean(),r[kk==x].mean())) for x in sorted(set(kk))]
