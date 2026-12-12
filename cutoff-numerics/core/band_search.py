"""Search using only theoretical covariance tables, separately for each grid.
Level is fixed once for each parameter pair and does not depend on a sky.
"""
from bands import kernels, intersect, SIZE
import numpy as np,csv
rows=[]
for tag,name,order in [('shared','scalar',6),('refined','scalar3',8)]:
    g0,t,k,gt,diff=kernels(tag,name,order)
    for lo,hi,h in [(.5,5,.55),(1,3,.55)]:
        dd=diff(lo,hi)
        null=g0+gt-h*dd
        trials=[]
        for cut in [2.45,2.65,2.85,3.05,3.25,3.45]:
            ip=np.argmin(abs(k-cut))
            trial=intersect(t,null,k,ip,order=48)
            for ratio in [.2,.5,1.,2.,5.]:
                lower=SIZE/max(1.,ratio)
                upper=.1/max(1.,ratio)
                for _ in range(12):
                    mid=(lower+upper)/2
                    if trial(mid,mid*ratio)['size_upper']<.00132:lower=mid
                    else:upper=mid
                a=trial(lower,lower*ratio)
                if a['size_upper']<SIZE:trials.append((a['power'],ip,lower,lower*ratio))
        power,ip,b,e=max(trials)
        a,cells,_,_,_=intersect(t,null,k,ip,order=96)(b,e,True)
        with open(tag+('_wide_cells.csv' if lo==.5 else '_narrow_cells.csv'),'w') as f:
            w=csv.DictWriter(f,fieldnames=cells[0].keys());w.writeheader();w.writerows(cells)
        assert a['size_upper']<SIZE and abs(a['power']-power)<1.e-7
        rows.append(dict(grid=tag,q_low=lo,q_high=hi,h=h,**a))
        print(rows[-1],flush=True)
with open('band_search.csv','w') as f:
    cw=csv.DictWriter(f,fieldnames=rows[0].keys());cw.writeheader();cw.writerows(rows)
