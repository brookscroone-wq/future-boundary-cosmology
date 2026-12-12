"""Test an externally specified 2014 tensor shape on the joint primary T/E/B forecast.
See README.md. The witness family has one scale, Liu et al. (2014) Eq. (15), n=3.
"""
import sys, argparse, os
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--release',type=Path,default=HERE.parent/'inputs'/'future-boundary-tests')
p.add_argument('--angular',type=Path,default=HERE.parent/'work'/'angular_all.npz')
p.add_argument('--order',type=int,default=6)
p.add_argument('--cutoff',type=float,default=100.)
p.add_argument('--output',type=Path,default=HERE/'liu_uniform.csv')
p.add_argument('--trials',type=Path)
p.add_argument('--exponential',type=float,default=None)
args=p.parse_args()
def shape(qc,q):
    if args.exponential is not None:
        return -np.expm1(-np.power(q/qc,args.exponential))
    return 1/(1+(qc/q)**3)
root=args.release/'experiments'
sys.path.insert(0,str(root/'primary'))
from joint import pair_ratios,knots
from power_bound import enclosing_pair,pair_power
from enclose import moment_upper
# Select trial knees using a smooth interpolation of B-mode spectra only.
# All actual primary projections, including B, are recomputed from scratch below.
grid=np.logspace(0.,8.,1025)
if args.trials is None:
    with np.load(root/'spectra'/'baseline_sky.npz') as b:
        f=b['ratios']
        dof=2*b['ell']+1.
    sys.path.insert(0,str(root/'spectra'))
    from projection import Projection
    sky=Projection(args.release/'angular_final.npz',args.release/'sky'/'stress_transfer.csv',cutoff=100.,order=4)
    x=np.linspace(-3,3.4,321)
    response=np.vstack([shape(np.exp(y[:,None]),np.exp(sky.full_logq))@sky.full_weight[:len(dof)].T for y in np.array_split(x,12)])
    interp=CubicSpline(x,response)
    pick=np.unique(np.r_[np.arange(0,1024,16),1023])
    trials=[]
    for i in pick:
        def cost(c):
            r=(f[i+1]+f[i])/(2*interp(c))
            return .5*dof@(r-1.-np.log(r))
        fit=minimize_scalar(cost,bounds=(-3.,3.4),method='bounded')
        def power(c):
            g=interp(c)
            vals,df=enclosing_pair(f[i+1]/g,f[i]/g,dof)
            return pair_power(vals,df)
        alt=minimize_scalar(power,bounds=(fit.x-.15,fit.x+.15),method='bounded',options={'xatol':1.e-5})
        trials.append(min([fit.x,alt.x],key=power))
    qc=np.exp(np.interp(np.arange(1024),pick,trials))
    del sky,response
else:
    qc=np.loadtxt(args.trials,delimiter=',',skiprows=1)[:,2]
# Integrate in ell batches. Outer products are positive under both hypotheses.
with np.load(args.angular) as data:
    q,ell,delta,scalar,cal,tensor=(data[k] for k in ['q','ell','delta','scalar','cal','tensor'])
    ell=ell.astype(float)
assert np.all(ell==np.arange(2,201))
tab=args.release/'sky'/'stress_transfer.csv' if args.cutoff<=100 else root/'primary'/'extended'/'stress_transfer.csv'
spline=CubicSpline(*np.loadtxt(tab,delimiter=',',skiprows=1).T,extrapolate=False)
z,w,n=knots(q,spline,args.cutoff,args.order,.06)
T2=np.zeros(len(z))
T2[:n]=spline(np.exp(z[:n]))**2
delta[0]*=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
K=np.empty((len(ell),4,len(z)))
for i in range(0,len(ell),10):
    sl=slice(i,i+10)
    t,e,b=CubicSpline(np.log(q),delta[:,sl,:],axis=-1)(z)
    K[sl]=np.stack([t*t,e*e,b*b,t*e],axis=1)*w*cal
fac=tensor[:,:3]/K[:,:3].sum(axis=-1)
K[:,:3]*=fac[:,:,None]
K[:,3]*=np.sqrt(fac[:,0]*fac[:,1])[:,None]
def project(a,b):
    return np.vstack([(1/(1+y[:,None]*b))@K.reshape(-1,len(z)).T for y in np.array_split(a,16)]).reshape(len(a),len(ell),4)
Y=project(grid,T2)*3.6+scalar
X=np.vstack([shape(y[:,None],np.exp(z))@K.reshape(-1,len(z)).T for y in np.array_split(qc,16)]).reshape(len(qc),len(ell),4)*3.6+scalar
nu=np.repeat(2*ell+1,3)
out=[]
for i,ref in enumerate(X):
    lo=pair_ratios(Y[i+1],ref).ravel()
    hi=pair_ratios(Y[i],ref).ravel()
    assert np.max(lo-hi)<2.e-12
    lo,hi=np.minimum(lo,hi),np.maximum(lo,hi)
    vals,df=enclosing_pair(lo,hi,nu)
    power=pair_power(vals,df,order=48)
    power2=pair_power(vals,df,order=96)
    m=moment_upper(lo,hi,nu)
    D=.5*nu@np.maximum(lo-1-np.log(lo),hi-1-np.log(hi))
    out.append([grid[i],grid[i+1],qc[i],D,m,power,power2])
np.savetxt(args.output,np.asarray(out),delimiter=',',comments='',header='alpha_low,alpha_high,qc,D_upper,moment_upper,NP48,NP96')
for stop in [1e5,1e6,1e7,1e8]:
    ans=np.array([r for r in out if r[1]<=stop])
    print(stop,ans[ans[:,-1].argmax()], 'max moment',ans[:,4].max(),'max inversion gap',abs(ans[:,-1]-ans[:,-2]).max())
