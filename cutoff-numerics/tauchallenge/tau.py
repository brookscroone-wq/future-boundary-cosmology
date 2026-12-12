"""Discrete optical-depth and reionization-width stress test for a fully linked null."""
import sys, argparse, csv, os
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--core',type=Path,default=here.parent/'core',help='folder with joint.py, power_bound.py and stress_transfer.csv')
p.add_argument('--out',type=Path,default=here)
p.add_argument('--fine',action='store_true')
p.add_argument('--partial',action='store_true',help='Use a conservative 55% scalar-deficit floor')
p.add_argument('--generate',action='store_true',help='generate all covariance grids with CAMB')
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
core=args.core
if not core.exists() and (here.parents[1]/'stage1/core').exists():core=here.parents[1]/'stage1/core'
sys.path.insert(0,str(core.resolve()))
from joint import knots
from power_bound import SignedLaw, SIZE
tag='fine' if args.fine else 'base'
order=8 if args.fine else 6
pivot_b=2.66 if args.partial else 2.34
ell=np.arange(2,31)
n=ell*2+1
cuts=np.unique(np.round(np.r_[0.,np.arange(.25,1.8,.05),np.arange(1.8,4.21,.01 if args.fine else .02),np.arange(4.25,5.51,.05),2.34],9))
settings=[(tau,dz) for dz in [.5,1.5] for tau in [.047,.054,.061]]
def write(filename,rows):
    with open(args.out/(tag+'_'+filename+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def transfer(tau,dz,tensor):
    import camb
    p=camb.CAMBparams()
    p.set_cosmology(H0=67.4,ombh2=.0224,omch2=.315*.674**2-.0224,
       mnu=0,nnu=3.044,tau=tau,TCMB=2.7255,YHe=.2454)
    p.Reion.delta_redshift=dz
    p.InitPower.set_params(As=2.1e-9,ns=.965,r=.01 if tensor else 0,nt=0)
    p.WantScalars=not tensor
    p.WantTensors=tensor
    p.DoLensing=False
    if tensor:
        p.max_l_tensor=310
        p.max_eta_k_tensor=1600
        acc=3
        scale=np.pi/4*2.1e-11
    else:
        p.set_for_lmax(500,lens_potential_accuracy=0)
        acc=3 if args.fine else 2
        scale=4*np.pi*2.1e-9
    p.set_accuracy(AccuracyBoost=acc,lAccuracyBoost=acc,lSampleBoost=50)
    p.Accuracy.AccurateBB=tensor
    p.Accuracy.SourcekAccuracyBoost=acc if tensor else 1
    p.Accuracy.IntkAccuracyBoost=2*acc if tensor else 2
    result=camb.get_results(p)
    td=result.get_cmb_transfer_data('tensor' if tensor else 'scalar')
    cl=result.get_tensor_cls if tensor else result.get_unlensed_scalar_cls
    ref=cl(lmax=30,raw_cl=True,CMB_unit='muK')[ell]
    assert np.array_equal(td.L[:len(ell)],ell)
    q=td.q*299792.458/67.4
    d=td.delta_p_l_k[:3 if tensor else 2,:len(ell)].copy()
    d[0 if tensor else 1]*=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))[:,None]
    if tensor:
        endpoint=CubicSpline(*np.loadtxt(core/'stress_transfer.csv',delimiter=',',skiprows=1).T,extrapolate=False)
        logs,w,nlow=knots(q,endpoint,100.,order,.06)
        t2=np.zeros_like(logs)
        t2[:nlow]=endpoint(np.exp(logs[:nlow]))**2
    else:
        edges=np.log(np.unique(np.r_[q,np.arange(q[0],70.,.05)]))
        z,w=leggauss(order);h=np.diff(edges)[:,None]/2
        logs=(edges[:-1,None]+(1+z)*h).ravel()
        w=(w*h).ravel()*(np.exp(logs)*67.4/299792.458/.05)**(-.035)
        t2=np.zeros_like(logs)
    delta=CubicSpline(np.log(q),d,axis=-1)(logs)
    T,E=delta[:2]
    out=np.stack([T*T,E*E,delta[2]**2 if tensor else np.zeros_like(T),T*E],axis=1)*w*scale*(p.TCMB*1e6)**2
    num=3 if tensor else 2
    integrals=out.sum(axis=-1)
    err=abs(integrals[:,:num]/ref[:,:num]-1).max()
    err_te=np.max(abs(integrals[:,3]-ref[:,3])/np.sqrt(ref[:,0]*ref[:,1]))
    gain=ref[:,:num]/integrals[:,:num]
    out[:,:num]*=gain[:,:,None]
    out[:,3]*=np.sqrt(gain[:,0]*gain[:,1])[:,None]
    M=out.reshape(-1,len(logs)).T
    alt=((1./(1.+1.e5*t2))@M).reshape(len(ell),4)
    null=np.vstack([(1/np.sqrt(1+b[:,None]**6*np.exp(-6*logs)))@M for b in np.array_split(cuts,16)]).reshape(len(cuts),len(ell),4)
    diag=dict(tau=tau,dz=dz,tensor=tensor,accuracy=acc,ks=len(q),max_auto_error=err,max_TE_normalized=err_te,camb_version=camb.__version__)
    print(diag,flush=True)
    return alt,null,diag

def generate():
    targets=[];nulls=[];checks=[]
    for tau,dz in settings:
        a,b,e=transfer(tau,dz,False)
        c,d,f=transfer(tau,dz,True)
        targets.append(a+c);nulls.append(b+d)
        checks.extend([e,f]);write('projection',checks)
    np.savez_compressed(args.out/(tag+'_cov.npz'),target=targets[1],null=nulls,cuts=cuts,settings=settings)

if args.generate:generate()


def te(c):return c[...,[0,3,3,1]].reshape(*c.shape[:-1],2,2)

def evaluate(target,pivot,null,order):
    wb=np.maximum(1./target[:,2]-1./pivot[:,2],0)
    wt=[]
    for a,b in zip(te(target),te(pivot)):
        e,v=eigh(a,b)
        wt.append(v*np.sqrt(np.maximum(1.-1/e,0.)))
    wt=np.asarray(wt)
    def coefs(x):
        b=x[...,2]*wb
        t=np.linalg.eigvalsh(wt.swapaxes(-1,-2)@te(x)@wt)
        return b,-np.maximum(t,0.).reshape(*b.shape[:-1],-1)
    b,t=coefs(null);bt,tt=coefs(target);b0,t0=coefs(pivot)
    n2=np.repeat(n,2)
    def law(v,d):return SignedLaw(v,d,order=order)
    bl=[[law(v,n) for v in x[1:]] for x in b]
    tl=[[law(v,n2) for v in x] for x in t]
    def quant(m,p):
        z=brentq(lambda z:m.cdf_z(z)-p,-9.,5.,xtol=1.e-11)
        return m.mean+z*m.std
    def cdf(m,value):
        z=(value-m.mean)/m.std
        return 1. if z>7 else np.clip(m.cdf_z(max(z,-7.)),0.,1.)
    b1=law(bt,n);t1=law(tt,n2);b0=law(b0,n);t0=law(t0,n2)
    def trial(lb,lt,details=False):
        ub,ut=quant(b0,lb),quant(t0,lt)
        pb=np.array([[cdf(m,ub) for m in x]+[1.] for x in bl])
        pt=np.array([[cdf(m,ut) for m in x] for x in tl])
        envelope=np.minimum(1.,pb+1.e-9)*np.minimum(1.,pt+1.e-9)
        ix,iy=np.unravel_index(np.argmax(envelope),envelope.shape)
        ans=dict(pivot=pivot_b,level_B=lb,level_TE=lt,threshold_B=ub,threshold_TE=-ut,
                 target_B=cdf(b1,ub),target_TE=cdf(t1,ut),power=cdf(b1,ub)*cdf(t1,ut),
                 nominal_size=envelope[1].max(),three_size=envelope[:3].max(),
                 six_size=envelope.max(),worst_tau=settings[ix][0],worst_dz=settings[ix][1],worst_lo=cuts[iy])
        if details:
            rows=[dict(tau=tau,dz=dz,lo=a,hi=d,p_B=pb[j,i],p_TE=pt[j,i],size_bound=envelope[j,i])
                  for j,(tau,dz) in enumerate(settings) for i,(a,d) in enumerate(zip(cuts,np.r_[cuts[1:],np.inf]))]
            return ans,rows
        return ans
    return trial
def run():
    with np.load(args.out/(tag+'_cov.npz')) as z:
        target,null=z['target'],z['null']
        assert np.array_equal(cuts,z['cuts']) and np.array_equal(settings,z['settings'])
    assert np.min(np.linalg.eigvalsh(te(null[:,:-1]-null[:,1:])))>-1.e-10
    assert np.min(null[:,:-1,:,2]-null[:,1:,:,2])>-1.e-12
    if args.partial:
        # Only the TE blocks are replaced. This envelope adds .45(T_0-T_b)
        # to the largest allowed scalar-plus-tensor covariance at a 55% floor.
        for j in [0,1,3]:null[:,:, :,j]=.55*null[:,:,:,j]+.45*null[:,:1,:,j]
    suffix='partial_' if args.partial else ''
    pivot=null[1,np.flatnonzero(cuts==pivot_b)[0]]
    a=evaluate(target,pivot,null,48)
    print('Default',a(.022,.022),flush=True)
    trials=[]
    for ratio in [.25,.5,1.,2.,4.,8.,16.]:
        lo,hi=SIZE/max(1.,ratio),.3/max(1.,ratio)
        for _ in range(14):
            mid=(lo+hi)/2
            if a(mid,mid*ratio)['six_size']<.0013:lo=mid
            else:hi=mid
        b=a(lo,lo*ratio)
        trials.append(b);print('Candidate',b,flush=True)
    best=max(trials,key=lambda x:x['power'])
    b=evaluate(target,pivot,null,96)
    good,cells=b(best['level_B'],best['level_TE'],True)
    assert abs(good['power']-best['power'])<1e-8 and abs(good['six_size']-best['six_size'])<1e-8
    assert good['six_size']<SIZE
    print('Best',good,flush=True)
    original,initial_cells=b(.022,.022,True)
    rates=(.024,.006) if args.partial else (.00318,.00318)
    uniform,common_cells=b(*rates,True)
    write(suffix+'common_cells',common_cells)
    assert uniform['six_size']<SIZE
    write(suffix+'summary',[original,good,uniform])
    write(suffix+'cells',cells)
    # At each positive finite node the previous cell has the B probability
    # and the next cell has the TE probability at exactly the same turnover.
    probe=[]
    for tau,dz in settings:
        arr=[r for r in initial_cells if r['tau']==tau and r['dz']==dz]
        for a,d in zip(arr,arr[1:]):
            assert a['hi']==d['lo']
            if d['lo']==1.55:
                probe.append(dict(tau=tau,dz=dz,b=d['lo'],small_B=a['p_B'],
                                  large_TE=d['p_TE'],product=a['p_B']*d['p_TE']))
    if not args.partial:write('nominal_check',probe)
if __name__=='__main__':run()
