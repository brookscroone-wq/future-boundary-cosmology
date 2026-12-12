"""Integrate the independent CLASS transfer table in q, not log q.

Use the original endpoint and decision kernel to isolate changes of Boltzmann solver.
Inputs are produced by run_class.py and the original analysis archive.
"""
from pathlib import Path
import argparse,csv,sys,json
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.linalg import eigvalsh

SIZE=ndtr(-3)
POINTS=[(17011.2230021,2.968465),(1.e8,13.55758)]

def quadrature(q,trans,n=6,cutoff=100.):
    # Split near narrow terminal transmission peaks. In each interval
    # the transfer functions are integrated in q with dq/q measure.
    roots=trans.roots(extrapolate=False)
    roots=roots[(roots>q[0])&(roots<cutoff)]
    half=1.e-4/np.abs(trans(roots,1))
    rad=half[:,None]*2.6**np.arange(-1.,11.)
    xx=np.r_[q[q<cutoff],roots,(roots[:,None]+rad).ravel(),(roots[:,None]-rad).ravel(),cutoff]
    xx=np.unique(xx[(xx>=q[0])&(xx<=cutoff)])
    def gauss(edges,order):
        x,w=roots_legendre(order)
        t=.5*np.diff(edges)
        y=edges[:-1,None]+t[:,None]*(1+x)
        return y.ravel(), (t[:,None]*w/y).ravel()
    q0,w0=gauss(xx,n)
    q1,w1=gauss(np.r_[cutoff,q[q>cutoff]],max(3,n//2))
    return np.r_[q0,q1],np.r_[w0,w1],np.r_[trans(q0)**2,np.zeros(len(q1))]

def amplitude_kernel(inp,endpoint,n):
    table=np.loadtxt(endpoint,delimiter=',',skiprows=1)
    tf=CubicSpline(*table.T,extrapolate=True)
    q=inp['q']
    k,w,tsq=quadrature(q,tf,n)
    delta=inp['delta']
    out=np.empty((199,4,len(k)))
    norm=4*np.pi*2.1e-11*w
    for first in range(0,199,8):
        s=slice(first,first+8)
        a,b,c=CubicSpline(q,delta[:,s,:],axis=-1)(k)
        for i,d in enumerate([a*a,b*b,c*c,a*b]):
            out[s,i]=d*norm
    return k,tsq,out.reshape((199*4,-1))

def project(kernel,k,t,vals,kind,tilt=0):
    output=[]
    scalar=(k*(67.4/299792.458)/.05)**tilt
    for i in range(0,len(vals),24):
        x=np.asarray(vals[i:i+24])[:,None]
        curves=(1./(1.+x*t)) if kind=='target' else 1/np.sqrt(1+(x/k)**6)
        output.append(((curves*scalar)@kernel.T).reshape((len(x),199,4)))
    return np.vstack(output)

def ratios(a,b):
    # Generalized eigenvalues of 2x2 TE, solved by trace and determinant
    # of the Cholesky-whitened block. Center at I for nearly equal laws.
    L=b[:,0]
    s=b[:,3]/L
    R=b[:,1]-s*b[:,3]
    x=(a[:,0]-L)/L
    d=a[:,3]-b[:,3]
    z=(a[:,1]-b[:,1]-2*s*d+s*s*(a[:,0]-L))/R
    y=(d-s*(a[:,0]-L))/np.sqrt(L*R)
    rad=np.hypot((x-z)*.5,y)
    mid=1.+(x+z)*.5
    ans=np.column_stack((a[:,2]/b[:,2],mid-rad,mid+rad))
    assert np.all(ans>0)
    return ans

def kl(r,dof):
    x=r-1
    return .5*np.dot(dof,(x-np.log1p(x)))

def write_rows(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def sky_test(name,inp,scalar,endpoint,old,order,out,full=False):
    from power_bound import pair_power
    k,T2,K=amplitude_kernel(inp,endpoint,order)
    q=inp['q']
    ell=inp['ell']
    nu=2*ell+1.
    raw=inp['ref']
    flat=K.sum(axis=1).reshape(199,4)
    reconstructed=flat[:,:3]/raw[:,:3]-1.
    compare=raw[:,2]*(2.7255e6)**2/np.load(old/'angular_final.npz')['bb'][:199]-1
    summary=dict(k_nodes=len(q),qmin=float(q[0]),qmax=float(q[-1]),
        max_dq=float(np.diff(q).max()),quad_nodes=len(k),order=order,
        max_auto_error=np.max(abs(reconstructed),axis=0).tolist(),
        max_cross_error=float(np.max(abs((flat[:,3]-raw[:,3])/np.sqrt(raw[:,0]*raw[:,1])))),
        flat_class_vs_camb_BB_at_2=float(compare[0]),max_flat_class_vs_camb_BB=float(np.max(abs(compare))))
    (out/(name+'_checks.json')).write_text(json.dumps(summary,indent=2)+'\n')
    data=[];norms=[]
    for tilt in ([0.,-.04,.04] if name=='base' else [0.]):
        target=project(K,k,T2,[a for a,c in POINTS],'target',tilt)
        rival=project(K,k,T2,[c for a,c in POINTS],'rival',tilt)
        reference=project(K,k,T2,[0.],'target',tilt)[0]
        for i,((alpha,qc),tg,rv) in enumerate(zip(POINTS,target,rival)):
            bb_t=tg[:,2]/reference[:,2]; bb_r=rv[:,2]/reference[:,2]
            a=bb_t/bb_r
            row=dict(case=name,nt=tilt,alpha=alpha,qc=qc,F2=bb_t[0],G2=bb_r[0],
                D_flat=kl(bb_t,nu),D_smooth=kl(a,nu),max_frac_resid=max(abs(a-1.)),
                power_flat=pair_power(bb_t,nu),power_smooth=pair_power(a,nu))
            if name in ['base','base_order10','fine','coarse']:
                rat=ratios(3.6*tg+scalar,3.6*rv+scalar).ravel()
                row['D_all_r036']=kl(rat,np.repeat(nu,3))
                row['power_all_r036']=pair_power(rat,np.repeat(nu,3))
            data.append(row)
            if tilt==0:
                norms.extend(dict(alpha=alpha,ell=int(l),flat_BB_uK2=f*(2.7255e6)**2,F=t,G=g) for l,f,t,g in zip(ell,reference[:,2],bb_t,bb_r))
                print(name,round(alpha),row['D_flat'],row['D_smooth'],row['power_smooth'],row.get('power_all_r036'),flush=True)
    write_rows(out/(name+'_pairs.csv'),data)
    write_rows(out/(name+'_curves.csv'),norms)
    if full:
        enclose(k,T2,K,nu,scalar,old,out,name)

def moment(hi,lo,df):
    limit=min(1.e8,.999999/(hi.max()-1)) if hi.max()>1 else 1.e8
    def score(x):
        t=np.exp(x)
        def summand(d):
            return -.5*(t*np.log1p(d)+np.log1p(-t*d))
        m=np.dot(df,np.maximum(summand(hi-1),summand(lo-1)))
        return (t*np.log(SIZE)+m)/(1+t)
    return np.exp(minimize_scalar(score,bounds=(-12,np.log(limit)),method='bounded').fun)

def enclose(k,t,K,nu,scalar,old,out,name):
    from power_bound import pair_power,enclosing_pair
    primary=old/'experiments'/'primary'
    bins=np.loadtxt(primary/'trial_knees.csv',delimiter=',',skiprows=1)
    ab=np.r_[bins[:,0],bins[-1,1]]
    assert np.allclose(ab[1:],bins[:,1])
    pq=project(K,k,t,ab,'target')
    df=np.repeat(nu,3)
    for flags in ['joint','tensor']:
        knee=np.loadtxt(primary/'tensor_knees.csv',delimiter=',',skiprows=1)[:,2] if flags=='tensor' else bins[:,2]
        rq=project(K,k,t,knee,'rival')
        s=scalar/3.6 if flags=='joint' else 0.
        rows=[]
        for i,trial in enumerate(rq):
            hi=ratios(pq[i]+s,trial+s).ravel()
            lo=ratios(pq[i+1]+s,trial+s).ravel()
            assert np.max(lo-hi)<5.e-12
            lo,hi=np.minimum(lo,hi),np.maximum(lo,hi)
            mh=moment(hi,lo,df)
            ph=pair_power(*enclosing_pair(lo,hi,df)) if mh>.003 else np.nan
            rows.append(dict(alpha_lo=ab[i],alpha_hi=ab[i+1],qc=knee[i],
                             moment=mh,inversion=ph,upper=min(mh,ph)))
        print(flags,max(rows,key=lambda row:row['upper']),flush=True)
        write_rows(out/(name+'_'+flags+'_intervals.csv'),rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--old',type=Path,default=Path(__file__).resolve().parent/'inputs')
    ap.add_argument('--order',type=int,default=6)
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--out',type=Path,default=Path('tables'))
    ap.add_argument('runs',nargs='+')
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.old/'experiments'/'primary'))
    scalar=np.load(args.data/'scalar.npz')['ref']
    for case in args.runs:
        model=np.load(args.data/(case+'.npz'))
        tag=case if args.order==6 else case+'_order'+str(args.order)
        sky_test(tag,model,scalar,args.old/'sky'/'stress_transfer.csv',args.old,
                 args.order,args.out,args.full)

