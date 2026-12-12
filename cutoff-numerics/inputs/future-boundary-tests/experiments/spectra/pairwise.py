"""Check the power ceilings with a likelihood-ratio calculation and simulated maps."""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nuisance'))
from power_bound import SIZE, SignedLaw, pair_power, enclosing_pair


def simulate(ratio,nu,n,seed):
    rng=np.random.default_rng(seed)
    null=(1.-ratio)/ratio
    alt=1.-ratio
    law=SignedLaw(null,nu,order=72)
    z=brentq(lambda x:law.cdf_z(x)-SIZE,-11.,0.)
    threshold=law.mean+z*law.std
    counts=np.zeros(2,dtype=int)
    for first in range(0,n,5000):
        draws=rng.chisquare(nu,(min(5000,n-first),len(nu)))
        counts+=np.sum(draws @ np.stack([null,alt],axis=1) < threshold,axis=0)
    return dict(draws=n,seed=seed,size=counts[0]/n,power=counts[1]/n,
                exact_power=pair_power(ratio,nu,order=72))


if __name__=='__main__':
    sky=np.load('baseline_sky.npz')
    nu=2.*sky['ell']+1.
    f=sky['ratios']
    g=sky['trial']
    power=[]
    for left,right,ref in zip(f[:-1],f[1:],g):
        ratio,dof=enclosing_pair(right/ref,left/ref,nu)
        power.append(pair_power(ratio,dof))
    worst=int(np.argmax(power))
    print('Largest numerical bound:',max(power),worst,flush=True)
    data=np.load('baseline_bench.npz')
    results={'pair_ceiling':max(power),'bin':worst,'curve':power}
    for idx in [5,9]:
        ratio=data['ratios'][idx]/data['trial'][idx]
        key=str(data['alpha'][idx])
        results[key]=simulate(ratio,nu,500000,47820+idx)
        print(key,results[key],flush=True)
    Path('pair_validation.json').write_text(json.dumps(results,indent=2))
