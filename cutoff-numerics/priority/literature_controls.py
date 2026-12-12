"""Literature-shaped primordial competitors for the benchmark primary BB sky.
See README.md for physical scope, sources and numerical methods.
"""
import sys, argparse, os, csv
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import minimize_scalar

HERE=Path(__file__).resolve().parent
def template(name,x):
    if name=='Kitazawa_50':
        return (1+x**(-2))**(-1.5)
    if name=='Liu_12':
        # 1 - j0(x)^2 + j1(x)^2 = 1 + cos(2x)/x^2 - sin(2x)/x^3 + sin(x)^2/x^4.
        j0=np.sinc(x/np.pi)
        y=1-j0*j0+((j0-np.cos(x))/x)**2
        return np.where(x<1.e-3,4*x*x/9-x**4/15,y)
    if name.startswith('Liu_15_n'):
        return 1/(1+x**(-int(name[-1])))
    if name.startswith('Exponential_'):
        return -np.expm1(-x**float(name.split('_')[1]))
    if name=='Dust_6':
        return 1/np.sqrt(1+x**(-6))
    raise ValueError(name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,default=HERE.parent/'inputs'/'future-boundary-tests')
    p.add_argument('--angular',type=Path,default=None)
    p.add_argument('--order',type=int,default=4)
    p.add_argument('--output',type=Path,default=HERE/'controls.csv')
    a=p.parse_args()
    exp=a.release/'experiments'
    sys.path[:0]=[str(exp/'nuisance'),str(exp/'spectra')]
    from projection import Projection
    from power_bound import pair_power
    sky=Projection(a.angular or a.release/'angular_final.npz',a.release/'sky'/'stress_transfer.csv',cutoff=100,order=a.order)
    ell=sky.ell[sky.ell<=200]
    assert np.all(ell==np.arange(2,201))
    nu=2*ell+1.
    W=sky.full_weight[:len(ell)]
    q=np.exp(sky.full_logq)
    alpha=np.array([17011.2230021,1.e5,1.e6,1.e8])
    targets=np.stack([sky.ratios(al)[:len(ell)] for al in alpha])
    def divergence(r):
        return .5*((r-1-np.log(r))@nu)
    rows=[]
    # A broad deterministic log search picks a bracket for a local refinement.
    # Any chosen competitor suffices for the upper bound on discrimination.
    for name in ['Kitazawa_50','Liu_12','Liu_15_n1','Liu_15_n2','Liu_15_n3','Dust_6','Exponential_3.0','Exponential_3.35']:
        def point(logqc):
            return W@template(name,q/np.exp(logqc))
        grid=np.linspace(np.log(.005),np.log(100),241)
        curves=np.vstack([(W@template(name,q[:,None]/np.exp(chunk)[None,:])).T for chunk in np.array_split(grid,10)])
        for a0,t in zip(alpha,targets):
            values=divergence(t[None,:]/curves)
            best=int(values.argmin())
            assert 0<best<len(grid)-1
            fit=minimize_scalar(lambda logqc:divergence(t/point(logqc)),bounds=(grid[best-1],grid[best+1]),method='bounded',options={'xatol':1e-10})
            assert fit.success
            qc=np.exp(fit.x)
            r=t/point(fit.x)
            power=pair_power(r,nu,order=96)
            power2=pair_power(r,nu,order=48)
            rows.append(dict(shape=name,alpha=a0,qc=qc,kc_Mpc_inv=qc*67.4/299792.458,
                flat_KL=divergence(t),KL=divergence(r),pair_power=power,inversion_abs_diff=abs(power2-power),
                F2_target=t[0],F2_rival=point(fit.x)[0],max_frac_diff=np.max(abs(r-1))))
            print(name,a0,qc,fit.fun,power,flush=True)
    with a.output.open('w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    main()
