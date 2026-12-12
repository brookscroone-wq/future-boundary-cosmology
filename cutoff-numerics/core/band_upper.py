"""All-mode ceiling for a minimum scalar link enforced only over a band."""
from power_bound import pair_power
from joint import pair_ratios
from bands import kernels
import numpy as np,csv
windows=[(0,2),(0,3),(0,4),(.5,5),(1,3),(1,4),(1,5),(1,6),(1.5,4),(2,4),(2,6)]
rows=[]
for tag,name,order in [('shared','scalar',6),('refined','scalar3',8)]:
    df=np.repeat(2*np.arange(2,201)+1,3)
    base=[];target=[];dd=[[] for w in windows]
    for i in range(0,199,25):
        g,t,k,gt,diff=kernels(tag,name,order,slice(i,i+25))
        base.append(g+gt);target.append(t)
        for u,win in enumerate(windows):dd[u].append(diff(*win))
    t=np.concatenate(target);g=np.concatenate(base,axis=1)
    for (lo,hi),d in zip(windows,dd):
        for h in [1.,.55,.48]:
            null=g-h*np.concatenate(d,axis=1)
            rat=np.array([pair_ratios(t,s) for s in null]).reshape(len(k),-1)
            dm=rat-1
            D=(dm-np.log1p(dm))@df/2
            i=np.argmin(D)
            p,ind=min((pair_power(rat[j],df),j) for j in range(max(i-3,0),min(i+4,len(k))))
            hi_prec=pair_power(rat[ind],df,order=96)
            assert abs(hi_prec-p)<1e-7
            rows.append(dict(grid=tag,q_low=lo,q_high=hi,h=h,b=k[ind],kl=D[ind],upper=hi_prec))
            print(tag,lo,hi,h,k[ind],hi_prec,flush=True)
with open('band_upper.csv','w') as f:
    cw=csv.DictWriter(f,fieldnames=rows[0].keys());cw.writeheader();cw.writerows(rows)
