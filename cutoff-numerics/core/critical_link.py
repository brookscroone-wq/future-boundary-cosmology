"""Pointwise lower and upper bounds at alpha=10^5. No optimization using draws."""
import csv,sys
import numpy as np
from pathlib import Path
from power_bound import pair_power,SIZE
from joint import pair_ratios
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'boltzmann'))
from intersection import intersect,camb_data,simulate

def certify(tag):
    z=dict(np.load(tag+'.npz'))
    eta=.48
    idx=np.argmin(abs(z['knee']-3.47))
    target=z['gs'][0]+z['f'][np.argmin(abs(z['alpha']-1.e5))]
    null=z['gs'][0]*(1.-eta)+z['gs'][idx]*eta+z['gt'][idx]
    rr=pair_ratios(target,null).ravel()
    df=np.repeat(2*z['ell']+1,3)
    upper=pair_power(rr,df,order=96)
    assert upper<.49
    # .55 floor. Size control over all cutoffs using all cells including the infinite tail.
    t,g,k=camb_data(tag+'.npz',.55)
    ip=np.argmin(abs(k-2.66))
    test=intersect(t,g,k,ip,order=96)
    rate=.025
    row,bins,tg,env,n=test(rate,rate,True)
    other=intersect(t,g,k,ip,order=48)(rate,rate)
    assert abs(other['power']-row['power'])<1.e-8
    assert abs(other['size_upper']-row['size_upper'])<1.e-8
    assert row['power']>.51 and row['size_upper']<SIZE
    mc_size=500000
    pa,ps=simulate(tg,env,n,row['threshold_B'],row['threshold_TE'],mc_size)
    with open(tag+'_link_cells.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=bins[0].keys());w.writeheader();w.writerows(bins)
    return dict(grid=tag,alpha=1.e5,eta_upper_test=eta,c_upper=z['knee'][idx],upper=upper,
           eta_lower_test=.55,**row,simulations=mc_size,MC_power=pa,MC_artificial_size=ps)
if __name__=='__main__':
    rows=[certify(t) for t in ['shared','refined']]
    print(rows)
    with open('critical.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

