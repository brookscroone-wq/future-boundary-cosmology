"""Power ceilings for a family of high-wavenumber continuations.

Default uses the compact projected moments. To rebuild them run
python tail_envelope.py --angular work/angular_all.npz --save tail_moments.npz
after generating CAMB transfers with core/generate.py. Use --out to save a table.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse, sys, csv
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'core'),str(root/'statcheck')]
from joint import knots,pair_ratios
from power_bound import enclosing_pair,pair_power,SIZE
from staircase import Fourier
b=3.9865886514553526
qU=np.array([6.,8.,10.,12.,20.])
xi=2.3e-8

def project(file,order,step):
    with np.load(file) as d:
        q,ell,delta=d['q'],d['ell'].astype(float),d['delta']
        cal,flat=d['cal'],d['tensor']
    assert np.array_equal(ell,np.arange(2,201))
    tr=CubicSpline(*np.loadtxt(root/'core/stress_transfer.csv',delimiter=',',skiprows=1).T,extrapolate=False)
    # Include all edges of the envelopes. Project the positive excess directly.
    z,w,n=knots(np.unique(np.r_[q,qU]),tr,100.,order,step)
    qz=np.exp(z)
    target=np.ones_like(z)
    target[:n]=1/(1+1.e5*tr(qz[:n])**2)
    g=1/np.sqrt(1+(b/qz)**6)
    curves=[np.ones_like(z),target,g]
    for cut in qU:
        high=qz>=cut
        curves.extend([np.where(high,1-g,0.),high.astype(float),
                       np.where(high,(cut/qz)**2,0.)])
    curves=np.stack(curves)
    kernels=curves*w*cal
    delta[0]*=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
    out=np.empty((len(curves),len(ell),4))
    for i in range(0,len(ell),6):
        sl=slice(i,i+6)
        t,e,B=CubicSpline(np.log(q),delta[:,sl],axis=-1)(z)
        for j,v in enumerate([t*t,e*e,B*B,t*e]):
            out[:,sl,j]=kernels@v.T
    corr=flat[:,:3]/out[0,:,:3]
    out[:,:,:3]*=corr
    out[:,:,3]*=np.sqrt(corr[:,0]*corr[:,1])
    return out[1:]

def check_power(r,nu):
    x=pair_power(r,nu,order=96)
    zero=Fourier((1-r)/r,nu,65.)
    one=Fourier(1-r,nu,65.)
    t=brentq(lambda u:zero.cdf_z(u)-SIZE,-10.,0.)
    raw=zero.mean+t*zero.sd
    y=one.cdf_z((raw-one.mean)/one.sd)
    assert abs(x-y)<1e-8,(x,y)
    return x,abs(x-y)

def evaluate(grid,proj):
    with np.load(root/'core/refined.npz') as a:
        scalar=a['gs'][0]
        nu=np.repeat(2*a['ell']+1,3)
    target=scalar+proj[0]
    g=proj[1]
    full=scalar+g
    base=pair_power(pair_ratios(target,full).ravel(),nu,order=96)
    for cut,(inc,hi,decay) in zip(qU,proj[2:].reshape(len(qU),3,*g.shape),strict=True):
        # high-q response centred on 1, with arbitrary sign and scale dependence.
        # The xi term on the two sides is retained at all q for convenience.
        for model,spread in [('original_deficit',inc),('one_percent',.01*hi),
                              ('one_percent_decay_2',.01*decay),('one_per_mille',.001*hi)]:
            lower=scalar+(1-xi)*g+inc-spread
            upper=scalar+(1+xi)*g+inc+spread
            low=pair_ratios(target,upper).ravel()
            high=pair_ratios(target,lower).ravel()
            assert np.all(high>=low-2e-13)
            pad=1.e-11
            r,n=enclosing_pair(low-pad,high+pad,nu)
            power,err=check_power(r,n)
            yield dict(grid=grid,b=b,alpha=1e5,q_cut=cut,p_over_H=cut/(.45*2*b/np.sqrt(3.)),
                       model=model,relative_slack=xi,base=base,ceiling=power,
                       inversion_difference=err)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angular', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--out', type=Path, default=Path('tail_envelope.csv'))
    a=p.parse_args()
    if a.angular:
        arrays={f'order{o}':project(a.angular,o,d) for o,d in [(6,.06),(10,.03)]}
        if a.save:np.savez_compressed(a.save,b=b,edges=qU,**arrays)
    else:
        with np.load(root/'tail_moments.npz') as cache:
            assert np.array_equal(qU,cache['edges']) and float(cache['b'])==b
            arrays={k:cache[k] for k in ['order6','order10']}
    rows=[r for tag,v in arrays.items() for r in evaluate(tag,v)]
    h=len(rows)//2
    err=max(abs(x['ceiling']-y['ceiling']) for x,y in zip(rows[:h],rows[h:]))
    print('Maximum power difference between integration settings',err,flush=True)
    assert err<1e-6
    with a.out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':main()
