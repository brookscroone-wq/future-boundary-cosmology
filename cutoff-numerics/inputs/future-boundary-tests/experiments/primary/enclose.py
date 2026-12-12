"""Upper bounds for a correlated T/E block and an independent B mode."""
from pathlib import Path
import argparse
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from joint import knots, pair_ratios
from power_bound import enclosing_pair, pair_power, SIZE

HERE = Path(__file__).resolve().parent


def project_many(data, endpoint, alpha, knee, order=6, step=.06, cutoff=100.):
    q, ell, delta = data['q'], data['ell'].astype(float), data['delta']
    table = np.loadtxt(endpoint, delimiter=",", skiprows=1)
    spline = CubicSpline(table[:,0],table[:,1],extrapolate=False)
    logq, weights, nlow = knots(q,spline,cutoff,order,step)
    T2 = np.zeros_like(logq)
    T2[:nlow] = spline(np.exp(logq[:nlow]))**2
    delta[0] *= np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
    kernel = np.empty((len(ell),4,len(logq)))
    for start in range(0,len(ell),8):
        sl = slice(start,start+8)
        T,E,B = CubicSpline(np.log(q),delta[:,sl,:],axis=-1)(logq)
        for j,spec in enumerate([T*T,E*E,B*B,T*E]):
            kernel[sl,j] = spec*weights*data['cal']
    correction = data['tensor'][:,:3] / kernel[:,:3].sum(axis=-1)
    kernel[:,:3] *= correction[:,:,None]
    kernel[:,3] *= np.sqrt(correction[:,0]*correction[:,1])[:,None]
    def project(parameters, template):
        result = []
        for i in range(0,len(parameters),64):
            curves = template(parameters[i:i+64,None])
            blocks = curves @ kernel.reshape(-1,len(logq)).T
            result.append(blocks.reshape(len(curves),len(ell),4))
        return np.concatenate(result,axis=0)
    future = project(alpha, lambda a:1/(1+a*T2))
    smooth = project(knee, lambda k:1/np.sqrt(1+k**6*np.exp(-6*logq)))
    return future,smooth


def moment_upper(a,b,nu):
    """Hölder inequality using the largest Gaussian likelihood-ratio moment per coordinate."""
    hi = max(1., float(np.max(b)))
    tmax = 1.e7 if hi==1 else min(1.e7,.99999/(hi-1))
    def log_moment(x,t):
        delta = x-1
        return -.5*nu*(t*np.log1p(delta)+np.log1p(-t*delta))
    def objective(log_t):
        t=np.exp(log_t)
        return (np.maximum(log_moment(a,t),log_moment(b,t)).sum()+t*np.log(SIZE))/(1+t)
    fit = minimize_scalar(objective,bounds=(-10,np.log(tmax)),method="bounded")
    return np.exp(fit.fun)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sky",type=Path,required=True)
    p.add_argument("--angular",type=Path,default=Path("angular_all.npz"))
    p.add_argument("--intervals",type=Path,default=HERE/"trial_knees.csv")
    p.add_argument("--output",type=Path)
    p.add_argument("--tensor-only",action="store_true",
                   help="Hypothetical perfect separation of all scalar modes")
    p.add_argument("--order",type=int,default=6)
    p.add_argument("--step",type=float,default=.06)
    p.add_argument("--cutoff",type=float,default=100.)
    p.add_argument("--r",type=float,default=.036)
    args = p.parse_args()
    inputs = np.loadtxt(args.intervals,delimiter=",",skiprows=1,usecols=(0,1,2))
    assert np.allclose(inputs[1:,0],inputs[:-1,1])
    grid = np.r_[inputs[:,0],inputs[-1,1]]
    data = np.load(args.angular)
    A, B = project_many(data,args.sky/'stress_transfer.csv',grid,inputs[:,2],args.order,args.step,args.cutoff)
    nu = np.repeat(2*data['ell']+1,3).astype(float)
    scalar = 0. if args.tensor_only else data['scalar']
    A = A * (args.r/.01) + scalar
    B = B * (args.r/.01) + scalar
    print("Projected",len(B),"pairs",flush=True)
    rows=[]
    for i,rival in enumerate(B):
        lo = pair_ratios(A[i+1],rival).ravel()
        hi = pair_ratios(A[i],rival).ravel()
        assert np.max(lo-hi)<3.e-12
        lo,hi = np.minimum(lo,hi),np.maximum(lo,hi)
        def kl(x):
            return .5*nu*(x-1-np.log(x))
        D = np.maximum(kl(lo),kl(hi)).sum()
        moment = moment_upper(lo,hi,nu)
        # The moment bound alone resolves many low-alpha bins. Use the more
        # expensive signed inversion when that initial bound exceeds 0.30%.
        envelope = np.nan
        if moment > .003:
            pair,df = enclosing_pair(lo,hi,nu)
            envelope = pair_power(pair,df)
        bound = min(moment, envelope) if np.isfinite(envelope) else moment
        rows.append([*inputs[i],D,moment,envelope,bound])
    rows=np.asarray(rows)
    print("Max KL, moment, inversion, combined",np.nanmax(rows[:,3:],axis=0))
    print("Worst", rows[np.argmax(rows[:,-1])])
    default_name = "tensor_intervals.csv" if args.tensor_only else "joint_intervals.csv"
    np.savetxt(args.output or HERE/default_name,rows,delimiter=",",comments="",fmt="%.15g",
               header="alpha_lo,alpha_hi,qc,D_upper,moment_upper,NP_upper,combined_upper")


if __name__=="__main__":
    main()
