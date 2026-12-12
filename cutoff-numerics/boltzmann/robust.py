"""Restricted B-only stress tests, with physical beta multiplied by tilted power."""
from pathlib import Path
import argparse,sys
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from crosscheck import quadrature,moment,write_rows,kl

def run(tag,model,nt,args):
    from power_bound import enclosing_pair,pair_power
    endpoint=np.loadtxt(args.old/'sky'/'stress_transfer.csv',delimiter=',',skiprows=1)
    spline=CubicSpline(*endpoint.T)
    q=model['q']
    k,w,t=quadrature(q,spline)
    b=CubicSpline(q,model['delta'][2],axis=-1)(k)
    nu=2*model['ell']+1
    u=(k*67.4/299792.458/.05)**nt
    b=b**2*(w*u)
    b/=b.sum(axis=1)[:,None]
    t=t*u
    alpha=np.logspace(0,8,1025)
    def batch(par,func):
        return np.vstack([func(par[i:i+64,None])@b.T for i in range(0,len(par),64)])
    P=batch(alpha,lambda a:1/(1+a*t))
    assert np.all(np.diff(P,axis=0)<1.e-13)
    nodes=np.linspace(np.log(k[0]),np.log(k[-1]),3100)
    index=np.rint((np.log(k)-nodes[0])/(nodes[1]-nodes[0])).astype(int)
    small=np.stack([np.bincount(index,weights=x,minlength=len(nodes)) for x in b])
    def knee(a,p):
        def cost(x):
            r=p/(small@(1+np.exp(6*(x-nodes)))**(-.5))
            return kl(r,nu)
        guess=np.log(.58*a**(1/6))
        fit=minimize_scalar(cost,method='bounded',bounds=(guess-1.5,guess+1.5),options={'xatol':1.e-10})
        assert fit.success
        return fit.x
    anchors=alpha[::8]
    knots=[knee(a,p) for a,p in zip(anchors,P[::8])]
    qc=np.exp(np.interp(.5*np.log(alpha[:-1]*alpha[1:]),np.log(anchors),knots))
    Q=batch(qc,lambda c:(1+(c/k)**6)**(-.5))
    data=[]
    for i,truth in enumerate(Q):
        hi=P[i]/truth;lo=P[i+1]/truth
        high,low=np.maximum(hi,lo),np.minimum(hi,lo)
        bound=moment(high,low,nu)
        norm=pair_power(*enclosing_pair(low,high,nu)) if bound>.0025 else np.nan
        data.append(dict(case=tag,nt=nt,alpha_lo=alpha[i],alpha_hi=alpha[i+1],qc=qc[i],
                         holder=bound,pair=norm,ceiling=min(bound,norm)))
    worst=max(data,key=lambda d:d['ceiling'])
    check=17011.2230021
    x=b@(1/(1+check*t))
    middle=np.exp(knee(check,x))
    y=b@((1+(middle/k)**6)**(-.5))
    summary=dict(case=tag,nt=nt,worst_lo=worst['alpha_lo'],worst_hi=worst['alpha_hi'],
                 worst_qc=worst['qc'],ceiling=worst['ceiling'],reference_alpha=check,
                 trial_qc=middle,ref_flat_D=kl(x,nu),ref_smooth_D=kl(x/y,nu),
                 ref_flat_power=pair_power(x,nu),ref_smooth_power=pair_power(x/y,nu))
    print('CLASS B',tag,nt,worst['ceiling'],summary['ref_smooth_power'],flush=True)
    return summary,data

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--old',type=Path,default=Path(__file__).resolve().parent/'inputs')
    ap.add_argument('--out',type=Path,default=Path('tables'))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.old/'experiments'/'primary'))
    rows=[];intervals=[]
    for tag in ['coarse','base','fine','low_tau','high_tau','wide','hyrec','massive']:
        with np.load(args.data/(tag+'.npz')) as model:
            for nt in ([0,-.0045,-.04,.04] if tag=='base' else [0]):
                r,d=run(tag,model,nt,args)
                rows.append(r)
                intervals.extend(d)
    write_rows(args.out/'robust_summary.csv',rows)
    write_rows(args.out/'robust_intervals.csv',intervals)

