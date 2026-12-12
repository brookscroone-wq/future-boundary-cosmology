"""Independent three-part test of a shared cutoff with fitted null amplitude.

All tests at Phi(-3), no fitted data. Uses two B ranges and one TE range.
Thresholds impose a minimum detectable high-ell amplitude as part of the
decision, rather than conditioning on an external observation of r.
"""
import numpy as np, csv, sys
from separate import upper_or_reduced
from joint import pair_ratios
from power_bound import SIZE,SignedLaw
from scipy.optimize import brentq
def components(data,a,c,r,rr,res,eta=.999999999999,rmax=.036):
    k,ell,aa,fs,gs,gt,L=data
    i=np.argmin(abs(c-k));j=np.argmin(abs(a-aa))
    n=2*ell+1
    obs=gs[0]+r/.01*fs[j]
    # B upper corner for weak r, B lower corner for strong r + small c
    low=(obs[:,2]+L*res)/(gt[i,:,2]*rr/.01+L*res)
    high=(obs[:,2]+L*res)/(gt[0,:,2]*rr/.01+L*res)
    # T/E upper corner for every r under large c and link >= eta
    te=pair_ratios(obs,gs[0]*(1-eta)+gs[i]*eta+gt[i]*rmax/.01)[:,1:]
    return [(np.minimum(low[:29],1.),n[:29]),(np.maximum(high[29:],1.),n[29:]),
            (np.maximum(te[:29].ravel(),1.),np.repeat(n[:29],2))]
def validate(comps,N=400000):
    rng=np.random.default_rng(57723)
    null=[]; alt=[]
    for ratio,n in comps:
        keep=abs(ratio-1)>1.e-9
        r=ratio[keep];n=n[keep]
        law=SignedLaw((1-r)/r,n,order=96)
        z=brentq(lambda x:law.cdf_z(x)-SIZE,-11,0)
        crit=law.mean+z*law.std
        X,Y=[],[]
        for i in range(0,N,4000):
            sim=rng.chisquare(n,size=(min(N-i,4000),len(n)))
            X.extend(sim@((1-r)/r)<crit)
            Y.extend(sim@(1-r)<crit)
        null.append(np.mean(X));alt.append(Y)
    return null+[np.mean(v) for v in alt]+[np.all(alt,axis=0).mean()]
def main(tag):
    z=np.load(tag+'.npz')
    data=[z[x] for x in ['knee','ell','alpha','f','gs','gt']]+[np.loadtxt('lensing.csv',delimiter=',',skiprows=1)[:,1]]
    tests=[]
    for a in [1e5,1e6,1e7]:
        for r in [.01,.001]:
            for res in [0.,.1,1.]:
                for eta in [1.,.5]:
                    cs=[2.23,2.968465] if eta==1 else [2.968465,3.7,4.5]
                    best=(0.,)
                    # fixed alternatives determine pivots before data. Exact
                    # validity requires only an admissible pivot, not optimality.
                    for c in cs:
                        for frac in [.2,.4,.55,.7,.8,.90,.95]:
                            comps=components(data,a,c,r,r*frac,res,eta)
                            # if no informative coordinates, use a coin at SIZE
                            # High B and T/E depend only on one of the pivots.
                            p=[upper_or_reduced(u,n) for u,n in comps]
                            best=max(best,(np.prod(p),data[0][np.argmin(abs(data[0]-c))],r*frac,*p))
                    tests.append([a,r,res,eta,*best])
    with open(tag+'_amplitude.csv','w') as f:
        w=csv.writer(f);w.writerow(['alpha','r_true','L_fraction','min_link','p_lower','c','r0','p_smallB','p_largeB','p_largeTE']);w.writerows(tests)
    if tag=='shared':
        checks=[]
        for row in tests:
            a,r,res,eta,p,c,r0,*_=row
            if r==.01 and eta==1 and a in [1e5,1e6] and res in [0.,1.]:
                checks.append([a,r,res,c,r0,p,*validate(components(data,a,c,r,r0,res,eta))])
        np.savetxt('amplitude_mc.csv',checks,delimiter=',',header='alpha,r,L_fraction,c,r0,lower,size_smallB,size_largeB,size_largeTE,alt_smallB,alt_largeB,alt_largeTE,joint',comments='')
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'shared')
